# Decoding a long memory experiment in windows

A repeated circuit can be decoded a few rounds at a time. The main benefit is a
bound on the detector data and graph needed at any one time. At distance 3 with a 3-round commit and
6-round buffer, binary matching also saved decoding time at all five 1,000-round
points compared. At distances 5 and 7, the whole graph won in the reported
comparisons.

This is an opt-in experiment in [`_window.py`](../shepherd/src/shepherd/decoders/_window.py).
It leaves the registered decoders and their default predictions unchanged.
Window cuts can change which corrections are possible. Even a successful match
can predict differently from decoding all rounds together. Compare logical errors
on the same shots before using a given window size.

## How it works

Let `d` be the code distance and `q` the qudit dimension. The experiments use
rotated surface-code memories with circuit-level noise. A memory with R physical
rounds has R + 1 detector rounds, including the endpoints. At d = 3 the first
and last detector rounds each have four columns and each interior round has eight.

1. Build the matching or union-find graph of a short example with the same
   interior rounds. Check that its detector and edge patterns repeat. The
   first and last rounds can differ from the interior.
2. Decode a block of `commit + buffer` detector rounds. An edge extending past
   the right cut ends at the boundary of this graph.
3. Keep the correction from edges that start in the first `commit` rounds.
   Accumulate the corresponding observables. Subtract the contribution to
   later detectors when decoding the next block. The final block keeps its
   entire correction.
4. Reuse graphs for identical window layouts. For union-find, preserving the
   incident edge order preserves growth tie breaking on an uncut graph with
   those orders. Binary matching can group runs of identical interior windows
   on C-contiguous `uint8` input. This requires matchable detectors, compatible
   incoming corrections, a projection fitting in 64 bits, prepared native
   tables and a favorable adaptive decision. The solver reuses
   overlapping events and exact solutions of small groups. Ambiguous cases
   return to the ordinary matching graph for that window.

A caller that already has the repeated edge graph can supply it directly.
Here `compiled` is a matching or union-find decoder built for the short
experiment, `layout` gives the detector counts in the first, interior and
last rounds, and `detections` has one row per shot for the full memory.

```python
from shepherd.decoders._window import WindowDecoder, edge_rounds

graph = edge_rounds(compiled, layout, preserve_order=True)
decoder = WindowDecoder(compiled, layout, commit=d, buffer=2*d, graph=graph)
predictions = decoder.decode_shots(detections)
```

Use a compatible graph, dimension, observable order and layout. Commit at
least one round and keep a buffer of at least one round covering the largest
edge span. A longer buffer can still change the answer relative to the full
graph. The optional matching modes `retry_unmatched=True` and
`retry_unmatched="left"` can revisit the entire history. All storage and
delay bounds below assume that retries are off.

## Storage and delay

For fixed geometry, shot count and block size, the forward pass has bounded
working storage. A dense input array still takes space proportional to R.
[`bench_window_memory.py`](bench_window_memory.py) also tests a reader that
keeps finalized detector blocks until their last overlapping window has used
them. It exercises the ordinary per-window path. The grouped native path
requires a dense byte array.

At commit 3 and buffer 6, a nonfinal window keeps three rounds after seeing
8, 7 and 6 subsequent detector rounds respectively. This measures the data
needed for a decision. The benchmark sampler finalizes blocks of 500 rounds,
so it may read up to 499 additional complete rounds and start contributions
to later rounds. The final observable predictions return at the end of the
experiment. There is no per-round output interface.

The following measurements used revision
`18f53fec68ef0942b308a56e423515befdf54d52`, one pinned AMD EPYC 7763 core,
native AVX2, d = 3, noise probability 0.001, 200 shots and seed 12345.
Each value is peak process RSS in MiB in a fresh process, measured after
sampling, hashing the detectors and decoding. The child processes hashed
observables and predictions after measuring RSS. The parent process compared
all three digests. Pairs give the dense-first and stream-first
orders. The latter also reversed the order of the two lengths.

| Decoder | q | Physical rounds | Dense input | Streamed input |
|---|---:|---:|---:|---:|
| Matching | 2 | 10,000 | 147.72 / 147.72 | 126.51 / 126.89 |
| Matching | 2 | 100,000 | 296.73 / 296.71 | 140.20 / 140.46 |
| Union-find | 3 | 10,000 | 300.52 / 242.39 | 215.25 / 217.17 |
| Union-find | 3 | 100,000 | 390.25 / 390.77 | 230.02 / 228.33 |

Inputs, sampled observables and window predictions agreed in all 12 process
pairs, including four 7-shot matching cases at 498 through 501 physical rounds.
The two long lengths each used at most 8,000 finalized columns in the reader,
four cached samplers and three cached graphs of at most 72 columns. This count
excludes unfinished sampler contributions, scratch arrays and solver tables.
Retaining more seeds can add sampler entries. Peak RSS varies between runs.

The same revision on dense binary input gave the following times. The first
call includes lazy setup and uses just one shot. The other column is the median of three calls on all
200 shots, excluding sampling. The short case has appreciable overhead.
Measurements plateau at long lengths on this machine.

| Physical rounds | First call (s) | µs per shot per round |
|---:|---:|---:|
| 100 | 0.004 | 0.027 |
| 1,000 | 0.013 | 0.005 |
| 10,000 | 0.004 | 0.004 |
| 100,000 | 0.005 | 0.004 |

## Dense binary matching

The following experiment compared the adaptive window decoder in
`6b1524b3e7b6e61e448a5aa3922c5a69c8f104d5` with the reference, which used the
individual-window loop from `7b0c8dd07beca732ecd96ab9c80e6ae006d17aec`
with the same native solver. The whole decoder used the uncut graph. Inputs
were fixed for all three methods, with fresh decoders for each run order.
The adaptive and individual loops agreed on predictions and retry state.
The whole decoder can give different answers.

Each pair is the forward / reverse median in **ns per physical round per shot**
on one pinned AMD EPYC 7763 core with AVX2, NumPy 2.5.5 and PyMatching 2.4.0.
Each median covers three warm calls with JIT and adaptive dispatch enabled.
Sampling, graph construction and the first decode are excluded. The last
column counts how many of four calls grouped windows in a separate replay.
The timed calls make their own decisions. A dash means the whole graph was
omitted for that length check.

For commit 3 and buffer 6, the adaptive candidate was faster than the whole decoder
in both orders at all five 1,000-round points compared below. Shorter runs
include overhead and order effects. The 100-round whole result at d = 3,
p = 0.001 and 4,096 shots varied especially strongly with order.

| d | Rounds | Shots | Commit + buffer | p | Seed | Individual | Adaptive candidate | Whole | Grouped calls of 4 |
|--:|--:|--:|:---|--:|--:|--:|--:|--:|--:|
|3|1000|4096|3 + 6|0.001|539027|40.570 / 40.086|4.384 / 4.396|7.763 / 7.693|4|
|3|1000|4096|12 + 3|0.001|539027|15.188 / 15.271|8.333 / 8.356|7.631 / 7.911|4|
|3|100|4096|3 + 6|0.001|840007|38.027 / 38.326|8.861 / 8.926|28.154 / 8.232|4|
|3|100|4096|3 + 6|0.005|840007|177.235 / 176.971|43.775 / 43.550|38.978 / 38.961|4|
|5|100|1024|5 + 10|0.001|840007|246.981 / 243.562|194.251 / 195.804|122.012 / 122.753|2|
|5|100|1024|5 + 10|0.005|539027|1857.761 / 1848.161|1279.413 / 1287.630|187.760 / 188.207|4|
|3|1000|1024|3 + 6|0.001|840007|47.286 / 49.659|4.546 / 4.559|31.985 / 32.114|4|
|3|1000|1024|12 + 3|0.001|840007|17.157 / 17.003|8.488 / 8.473|32.082 / 32.164|4|
|7|100|512|7 + 14|0.005|539027|4772.195 / 4631.568|4554.444 / 4529.746|469.212 / 467.801|4|
|7|100|512|7 + 14|0.001|840007|686.980 / 674.435|690.456 / 699.562|269.053 / 282.391|0|
|5|100|1024|20 + 5|0.005|539027|843.501 / 843.632|719.821 / 716.893|187.807 / 187.681|2|
|3|100|4096|12 + 3|0.001|840007|36.125 / 35.675|35.955 / 13.115|8.230 / 8.274|0|
|3|100|4096|12 + 3|0.005|840007|87.350 / 86.771|73.207 / 73.054|38.809 / 38.907|4|
|5|100|1024|20 + 5|0.001|840007|138.816 / 139.643|139.445 / 139.534|121.389 / 124.034|0|
|3|100|200|3 + 6|0.001|1|138.643 / 135.434|146.911 / 146.098|—|0|
|3|1000|200|3 + 6|0.001|1|111.330 / 117.843|5.371 / 5.363|—|4|
|3|10000|200|3 + 6|0.001|1|80.512 / 79.735|4.035 / 4.041|—|4|
|3|100000|200|3 + 6|0.001|1|81.369 / 81.947|3.893 / 3.911|—|4|
|3|100|4096|3 + 6|0.002|840007|66.223 / 65.959|16.453 / 16.486|15.589 / 15.598|4|
|3|1000|1024|3 + 6|0.005|840007|204.930 / 203.125|32.727 / 32.783|39.593 / 39.883|4|
|3|1000|4096|3 + 6|0.005|539027|185.243 / 182.867|31.967 / 31.794|39.671 / 39.577|4|
|3|1000|4096|3 + 6|0.002|539027|65.736 / 65.760|8.755 / 8.773|15.314 / 15.359|4|
|3|100|200|3 + 6|0.005|1|433.339 / 434.010|151.097 / 151.443|—|4|
|3|1000|200|3 + 6|0.005|1|294.509 / 291.662|34.315 / 34.364|—|4|
|3|10000|200|3 + 6|0.005|1|294.825 / 294.111|31.208 / 31.303|—|4|
|3|100000|200|3 + 6|0.005|1|297.755 / 297.818|31.111 / 31.132|—|4|

## Larger distances and union-find

Several additional experiments helped explain the gap. The following
variants were measured separately and are excluded from the prototype.

- For matching, carrying prices and pairs across a cut reduced some searches,
  but validating the incoming correction still required reading most of the
  neighbors. Extending the right endpoint across successive windows, checking
  the boundary as part of the observable projection, starting with implicit
  zero prices and revisiting changed boundary prices reduced repeated work, but the measured variants still
  trailed whole decoding at larger distances. A separate partial search bounded
  unseen partners. That experiment counted work and did not time decoding.
  Equal cost alone is insufficient when corrections disagree
  about the observables.
- For union-find, the first two growth steps can be represented by a state
  byte per detector, reconstructing partial growth when necessary. A variant
  specialized joining an unfired neighbor. Another deferred unfired leaves
  with one contact, preserving component sizes and replaying when further
  growth reached them. Specializing signs and counting root visits did not
  improve consistently. Even the faster variants lost to the whole graph on
  all 24 points tested.

Examples from the binary matching experiments used the window loop at
`125754e2e70d58c9c47eaabe2414deeebbd0abdf` and per-pair ambiguity checks
from `ce0e12e81be60440541e8f7a19062d022eb22643`. This comparison used
fixed native dispatch, 100 rounds, commit d, buffer 2d and 256 neighbors per
detector. The last column includes all four changes and extends through up to six
successive windows.
Times are forward / reverse medians of three warm calls on one pinned EPYC
7763 core in ns per shot per round. Setup and sampling are excluded.

| d | p | Shots | Seed | Whole | Per-pair checks | Extended search |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.001 | 1024 | 840007 | 31.200 / 31.100 | 87.479 / 87.468 | 67.065 / 67.169 |
| 5 | 0.005 | 1024 | 539027 | 198.002 / 197.824 | 591.428 / 593.068 | 485.177 / 485.039 |
| 7 | 0.001 | 512 | 840007 | 76.294 / 75.334 | 187.920 / 186.952 | 139.533 / 140.030 |
| 7 | 0.005 | 512 | 539027 | 493.114 / 489.200 | 1528.554 / 1542.609 | 1443.787 / 1440.252 |

For union-find the experiments started from
`64e5fd1511fdb45c544446aa9649e2028c8d4dc0` and used native kernels with
JIT disabled, 64 physical rounds, commit d and buffer 2d. The units and
timing method are the same. The table shows examples across dimensions.

| d | q | p | Shots | Whole | First two growth steps | Specialized joins |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2 | 0.001 | 1024 | 21.850 / 21.993 | 36.267 / 36.241 | 34.111 / 34.105 |
| 5 | 7 | 0.005 | 512 | 1556.626 / 1568.195 | 2241.006 / 2233.247 | 2128.122 / 2120.073 |
| 7 | 3 | 0.001 | 256 | 248.539 / 244.834 | 423.972 / 423.664 | 398.800 / 402.273 |
| 7 | 5 | 0.005 | 256 | 3166.829 / 3163.638 | 4689.872 / 4673.020 | 4464.559 / 4490.812 |

## Running the benchmarks

Install the matching versions of sdim and shepherd with native support and
the benchmark dependencies. Use one pinned CPU core in a quiet allocation.
Pin the process separately from setting the thread limits below.
Run from the repository root. Set the commit and buffer explicitly because
the standalone timing script defaults to 4d and d.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python benchmarks/bench_window_decoding.py time --distance 3 --dimension 2 \
    --commit 3 --buffer 6 --seed 12345 --rounds 100 1000 10000 100000 --shots 200
python benchmarks/bench_window_decoding.py compare --distance 3 --dimension 2 \
    --commit 3 --buffer 6 --seed 539027 --rounds 1000 --shots 4096 --p 0.001
python benchmarks/bench_window_memory.py --decoder pymatching --dimension 2 \
    --distance 3 --rounds 10000 100000 --shots 200 --first dense
python benchmarks/bench_window_memory.py --decoder pymatching --dimension 2 \
    --distance 3 --rounds 100000 10000 --shots 200 --first stream
```

For the ternary memory comparison use `--decoder union_find --dimension 3`
in the two memory commands. The memory benchmark supports Linux and macOS
with `resource.getrusage`. The `compare` command measures the installed window
and whole decoders in both orders over five timed calls per order. It builds
the whole graph, so use lengths that fit in memory. Its units are µs per shot
per round. The separate three-call experiments above include research
variants and a reference loop that the command does not run.
