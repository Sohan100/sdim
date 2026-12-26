# Sampling and decoding in one loop

Part of the [sdim documentation](../../README.md).

This page plans one C++ loop that draws the shots of a detector error model, decodes them and counts the logical errors. It is written so that someone who knows only this repository can build it. "Pieces" at the end has the order of work.

## Goal

The input is an error model, a compiled decoder, a seed and a number of shots. The output is the number of logical errors, or the predictions if the caller asks for them. A task of the loop takes one tile of shots of the event sampler. It draws the errors, makes the syndromes as sparse lists of detectors, decodes each shot and adds to its counts. There are no dense rows, and no array has a length that grows with the number of shots, except the predictions when they are asked for.

Today `run_batch` in `shepherd/src/shepherd/worker.py` does this in three steps, `sample_sparse`, `decode_shots_sparse` and `_wrong`, with NumPy arrays of all shots of the batch between them.

### What it gives

Piece 1 is built. ns for each shot, union-find at q = 2, `surface_code:rotated_memory_z` with d rounds, depolarizing noise after each gate and flips at preparation and measurement, all with p = 0.001. Four cores with AVX-512, medians of five new processes, each the best of three calls.

| d | shots | one thread, today | one thread, loop | four processes, today | four threads, today | four threads, loop |
|---|---|---|---|---|---|---|
| 5 | 524,288 | 297 | 283 | 77 | 97 | 70 |
| 11 | 65,536 | 2966 | 2818 | 1112 | 1121 | 754 |
| 21 | 16,384 | 26170 | 25265 | 9986 | 9381 | 6415 |

The four processes do the steps of `run_batch` with one thread each, as the workers of `collect`, without their start. The memory that a call at d = 5 adds to the process is as follows, in MB.

| shots | one thread, today | four processes, today | four threads, today | loop |
|---|---|---|---|---|
| 100,000 | 11 | 11 | 8 | 0 |
| 10,000,000 | 703 | 778 | 571 | 0 |

On one thread the loop saves about 4 %, because decoding is 90 to 98 % of the time. Faster decoding has to come from the decoder. The next section is about that.

## Where union-find spends its time

ns for each shot on one thread inside `decode_growth` before A below was built, same circuits, measured with the clock of the processor around each part. "Rest" is reading the rows, starting the shot and writing the result. The clocks themselves add up to 20 % to the totals at d = 5 and p = 0.001, and less elsewhere.

| q | d | p | fired | total | growth, round 1 | growth, later rounds | one edge and sums | peeling | clusters with loops | of these, lighter solutions | rest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 5 | 0.001 | 1.5 | 307 | 90 | 77 | 33 | 28 | 51 | 26 | 46 |
| 2 | 5 | 0.005 | 7.3 | 2708 | 413 | 508 | 193 | 123 | 1422 | 981 | 97 |
| 2 | 11 | 0.001 | 19.5 | 3033 | 1110 | 647 | 295 | 191 | 668 | 387 | 204 |
| 2 | 11 | 0.005 | 91.7 | 35295 | 6164 | 6261 | 2376 | 909 | 18581 | 11815 | 1158 |
| 2 | 21 | 0.001 | 145 | 25743 | 11765 | 4936 | 2195 | 1017 | 4389 | 2482 | 1858 |
| 2 | 21 | 0.005 | 682 | 299023 | 62253 | 61136 | 21353 | 4987 | 141798 | 87845 | 10426 |
| 3 | 5 | 0.001 | 1.8 | 445 | 113 | 100 | 47 | 37 | 122 | 63 | 47 |
| 3 | 5 | 0.005 | 8.5 | 3476 | 546 | 618 | 246 | 151 | 1866 | 1161 | 110 |
| 3 | 11 | 0.001 | 23.1 | 4388 | 1523 | 811 | 462 | 240 | 1236 | 598 | 246 |
| 3 | 11 | 0.005 | 110 | 46479 | 8563 | 7069 | 3141 | 1065 | 25528 | 15512 | 1310 |
| 3 | 21 | 0.001 | 173 | 35934 | 17588 | 6249 | 3711 | 1220 | 8032 | 3720 | 2103 |
| 3 | 21 | 0.005 | 815 | 382305 | 92692 | 67218 | 25891 | 5468 | 193929 | 115795 | 12824 |

The two columns of growth come from a second run, so a row doesn't add up exactly. A fired detector costs 160 to 250 ns at p = 0.001 and 370 to 470 ns at p = 0.005.

What this rules out:

- Clearing. The kernel already marks what it touched with the number of the shot and clears nothing. "Rest" is 3 to 7 % from d = 11 on.
- Equal syndromes. At d = 5 and p = 0.001 84 % of the shots repeat an earlier syndrome of 200,000, and 47 % are empty. At d = 11 and 21 none repeats.
- A table of solved clusters. The share of clusters with loops that came before, with the same edges and values, is 1 to 18 % at d = 11 and 21 for q = 2, and 1 to 37 % for q = 3.
- Peeling. It is 1 to 9 %.

### What would take the time away

**A. Round 1 by reading only (built).** In round 1 every fired detector grows all of its edges by a half. That wrote a state for each edge and put it on a list, although nearly all of these edges are never full. After round 1 the growth of an edge is the number of its ends that fired. So the round now looks only for edges with two fired ends and joins them, in the order of the earlier list. The state of an edge is made when a later round first touches it, from the marks of its two ends. The clusters, their order and the order of their edges stay the same, so the predictions do too.

Union-find is 1.14, 1.25 and 1.35 times as fast at d = 5, 11 and 21 with p = 0.001 and q = 2, and 1.08 to 1.13 times at p = 0.005. At q = 3 it is 1.10 to 1.34 and 1.07 to 1.12 times. The first version had a branch for each fired neighbour. About half of the gain was lost there, because no processor can predict that branch. Now the edge is written always and the length of the list grows by 0 or 1.

**B. Lighter solutions with bits (built).** A cluster with loops tries the combinations of its free edges and keeps the first lightest one, or goes down step by step if there are too many. Each step walked over a list of edges. 89 to 99 % of these clusters have at most 64 edges at q = 2. `native/src/light_solution.hpp` now holds a solution and each free row in words of bits, for up to 64, 128 and 256 edges, with a second plane at q = 3. A step is a few logic operations and a count of bits. The order of the combinations stays, so the first lightest one is the same. Larger clusters and q > 3 use the lists.

This makes union-find 1.11 to 1.16 times as fast at p = 0.001 and 1.18 to 1.54 times at p = 0.005, on top of A.

**C. Many shots side by side.** For round 1 an edge with two fired ends is the "and" of the rows of its two detectors, for 512 shots at once. This needs the dense rows by detector, so it goes against the sparse rows of the loop, and it can only save what A leaves of round 1, up to about 8 % of the total. Later rounds differ from shot to shot, and there it gives nothing.

ns for each shot on one thread before A and after B:

| d | p | q = 2 | times as fast | q = 3 | times as fast |
|---|---|---|---|---|---|
| 5 | 0.001 | 246 to 201 | 1.23 | 374 to 295 | 1.27 |
| 5 | 0.005 | 2523 to 1561 | 1.62 | 3215 to 2199 | 1.46 |
| 11 | 0.001 | 2758 to 1953 | 1.41 | 4061 to 3001 | 1.35 |
| 11 | 0.005 | 33161 to 22360 | 1.48 | 44709 to 32448 | 1.38 |
| 21 | 0.001 | 26033 to 16950 | 1.54 | 35158 to 24403 | 1.44 |
| 21 | 0.005 | 294730 to 208861 | 1.41 | 382781 to 293539 | 1.30 |

The number for C is an estimate from the profile, and nothing of it is built.

## What is there already

| Part | Where | What the loop takes from it |
|---|---|---|
| Tiles and seeds of the event sampler | `docs/design/noise-events.md`, `sdim/_poisson_plan.py` | A tile has at most 1,024 shots, a power of two. Each pair of a tile and a block has its own generator, so any thread can draw any tile |
| Sparse rows from the events | `event_rows` in `native/src/poisson_marks.cpp`, `SparseOut` in `native/src/poisson_sparse.hpp` | The fired detectors of whole tiles, sorted in each shot, for every q, with the observables dense |
| Sparse rows from a dense tile | `draw_tiles` in `native/src/poisson_rows.cpp` and `scan_rows` in `native/src/poisson_sparse.cpp` | The faster way when many detectors fire. `EventRows::sparse` has the rule that chooses |
| The stream in Python | `_EventRows.sparse` and `EventDemSampler` in `sdim/_dem_event_sampler.py` | The lock, the place in the stream, the number of threads |
| Union-find | `Grower` in `native/src/decode_growth.cpp` | One shot at a time from sparse detectors. One object for each thread, the tables are shared and only read |
| Exact matching at q = 2 | `Matcher` in `native/src/match_kernel.hpp`, used by `decode_match_sparse` in `native/src/decode_match.cpp` | One shot at a time, and it says when it can't decide |
| Folded models of loops | `Slider` in `native/src/decode_growth.cpp`, `MatchSlider` in `native/src/decode_match_folded.cpp`, `native/folded-decoder-graph.md` | The same decoders for models with many equal passes |
| Threads of a call | `on_team` in `native/src/team.hpp` | Work shared by tile, threads joined before the call returns |
| Ctrl+C | `Interrupt` in `native/src/interrupt.hpp` | A look for signals in the calling thread |

## Which decoders run inside

A decoder is inside the loop if it can predict one shot in C++ without the GIL.

| Decoder | Inside | What stays outside |
|---|---|---|
| `union_find`, also with weights | yes, for graphs where an edge has at most two detectors (`growth_tables` returns None for the others) | Shots that `Grower::decode` leaves, which are those with a very large cluster |
| `none` | yes, it predicts 0. It is the only decoder at composite q today. Only the tests use it, see piece 3 | nothing |
| `pymatching` at q = 2, not `fast` | the exact matcher in `match_kernel.hpp` | Shots that it leaves, among them all ties, go to PyMatching |
| `pymatching` at q > 2, `pymatching_keppens` | no | They run as today |
| Folded decoders | later, piece 6 | They run as today |
| Decoders in Python, decoders that read the fired errors, tasks with `correction` | no | They run as today |

### Shots that are left over

The loop never guesses. A shot that the kernel can't predict goes to a list with its number, its fired detectors with their values, and its observables. The call returns the list, and Python decodes it with the ordinary `decode_shots_sparse` of the same decoder and adds the result to the counts. So PyMatching is called from Python in blocks, as today, but only for the shots that need it, and not from inside a thread of the loop.

The list could hold every shot. So the Python side splits a long run into calls. A call has at most as many tiles as give 64 MB of leftovers if all of its shots are left, from the mean number of events of a shot, and at least one tile for each thread. The split changes no number. If more than half of the shots of a call are left, the rest of the run takes the way of today, since the loop only adds work then.

## How the draws stay the same

The rule is that the loop is not a new sampler and not a new decoder. For the same model, seed and place in the stream

    predictions of the loop == decoder.decode_shots_sparse(*sampler.sample_sparse(shots))

bit for bit, and the sampler is at the same place afterwards. This follows from four facts, and each has to be kept.

1. A shot depends on the model, the seed and its number in the stream. The loop draws whole tiles with the same kernel and the same key. If the run starts or ends inside a tile, it draws the tile whole and leaves the other shots out.
2. The sampler holds its lock during the call and moves `_next` by the number of shots only at the end. If the call raises, the place stays.
3. The predictions of `Grower` depend only on the tables, the limits and the shot. The loop passes the same limits as `CompiledUnionFind._decode_sparse`: `max_cluster_cells`, `DENSE_FALLBACK_MAX_CELLS` and `ENUM_CAP`.
4. Counts are sums over shots, so the order of the tiles doesn't matter. Each task has counts of its own, which are added at the end. Predictions are written to the row of the shot.

A block can need a count table that the plan doesn't have yet. Only Python makes them, so `prepare` makes them before the threads start, with the GIL. This is what `EventRows::sparse_shots` does today with `need_counts`.

A shot counts as an error if any observable differs from the prediction mod q. With post-selection a shot with a fired detector of the mask is a discard. It is not decoded and not an error, and it still counts as a shot, as in `run_batch`.

### The test that decides

`shepherd/tests/test_sample_and_decode.py` compares the loop with two separate calls. All of this has to be equal: predictions, errors, discards, the number of shots with a large cluster, the place of the sampler, and the rows of a further `sample` call.

- q = 2, 3, 5 and 65537 with `union_find`, with and without weights.
- q = 4 and 6 with `none`, because no other decoder takes a composite q.
- 1 and 4 threads.
- Runs that start and end at a tile edge, one shot before it and one after it, runs inside one tile, one shot, and no shots.
- Runs after other calls of the same sampler, and several runs one after another.
- Models with no detector, no observable, no mechanism, and with a mechanism that fires in every shot.
- Limits so low that all shots, some shots and no shots are left over.
- Post-selection of some, all and no detectors.
- Rows from the events and through dense tiles, and every instruction set that the machine has.

It needs the seeds of the sampler only, so it has no tolerance. A failure is a bug.

## Interfaces in C++

Two small abstract classes keep the sampler and the decoders apart. Neither file includes the other.

```cpp
// native/src/poisson_sparse.hpp. EventRows is one.
class TileSource {
public:
    virtual ~TileSource() = default;
    virtual int64_t tile_shots() const = 0;
    virtual int64_t dimension() const = 0;
    // Checks the shots first .. first + n - 1 and the columns, and makes the count tables. With the GIL, before any draw.
    virtual void prepare(int64_t first, int64_t n, int64_t detectors, int64_t observables) = 0;
    // Appends the rows of one whole tile. From any thread, without the GIL.
    virtual void draw_tile(int64_t tile, int64_t detectors, int64_t columns, Isa isa, SparseOut& out) = 0;
};
TileSource* tile_source_of(nanobind::handle rows);      // null for another object

// native/src/shot_decoder.hpp
class ShotDecoder {     // of one thread
public:
    virtual ~ShotDecoder() = default;
    // The prediction of a shot, reduced mod q. False if it is left to Python. `values` is null at q = 2.
    virtual bool decode(const int64_t* detectors, const uint32_t* values, size_t n, int64_t* out) = 0;
    virtual bool large() const { return false; }        // whether the last shot had a large cluster
};
```

`native/src/sample_decode.cpp` has the loop and knows only these two. A new decoder needs a `ShotDecoder` and a line in the function that makes it.

### Few tiles

A tile has up to 1,024 shots, and fewer where a dense tile would be larger than 512 KiB, 256 at d = 21. A run with fewer tiles than threads shares each tile in 16 parts. The first thread that comes draws it. The caller decodes one part alone and starts threads only if that saves more than twice what they cost. A batch of 1,024 shots at d = 11 and p = 0.005 takes 3.9 ms instead of 8.3 with matching and four threads.

## From a circuit to the number of logical errors

Rotated surface code, memory in Z, d rounds, q = 2, the same Stim file for all. `after_clifford_depolarization`, `before_measure_flip_probability` and `after_reset_flip_probability` are p. sdim runs `run_batch` with `pymatching`. 2.0.2 is its wheel with the shepherd of its release commit 880846a0. Stim 1.16.0 samples with `compile_detector_sampler` into packed bits, and PyMatching 2.4.0 decodes them with `decode_batch`. Four cores with AVX-512, medians of five new processes for each cell in both orders. For four, sdim has one process with four threads, and the others have four processes that start each batch together, of which the slowest counts.

ns for each shot in later batches. A batch has 131,072 shots at d = 3, 65,536 at d = 5, 16,384 and 8,192 at d = 11 for p = 0.001 and 0.005, and 4,096 and 1,024 at d = 21. Each process first runs at least eight such batches, or three seconds of them, and then the median of three counts:

| d | p | sdim, 1 | 2.0.2, 1 | Stim and PyMatching, 1 | sdim, 4 | 2.0.2, 4 | Stim and PyMatching, 4 | sinter, 4 workers |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.001 | 23 | 3204 | 116 | 9 | 1514 | 55 | 43 |
| 3 | 0.005 | 55 | 3080 | 272 | 19 | 1398 | 113 | 70 |
| 5 | 0.001 | 104 | 13666 | 633 | 37 | 6182 | 268 | 197 |
| 5 | 0.005 | 507 | 8585 | 2157 | 157 | 3660 | 801 | 802 |
| 11 | 0.001 | 1048 | 27580 | 9996 | 388 | 12517 | 5424 | 2275 |
| 11 | 0.005 | 7588 | 39486 | 32592 | 2741 | 14509 | 12252 | 10670 |
| 21 | 0.001 | 10866 | 65067 | 94244 | 4000 | 27261 | 45968 | 21597 |
| 21 | 0.005 | 101159 | 344962 | 294776 | 45830 | 148658 | 124008 | 133760 |

A new decoder needs some batches to reach these times. At d = 21 and p = 0.005 on one thread, calls of 1,024 shots with the tables made take 299, 168, 146, 136, 128 us for each shot and about 100 from the tenth on. A new decoder with a used sampler starts at 308 again. The likely reason is the solver's longer lists, which it makes when a shot first needs them, but this wasn't measured apart.

sinter 1.16.0 chooses its own batches, so its column isn't made the same way. It is the difference of two calls of `collect`, one with eight times the shots, without the start of the workers, the median of three.

ms for a whole new process that reads the circuit, sets everything up and counts the errors of 1,000 shots, with all imports, medians of seven:

| d | p | sdim | 2.0.2 | Stim and PyMatching |
|---|---|---|---|---|
| 3 | 0.001 | 142 | 345 | 326 |
| 3 | 0.005 | 144 | 344 | 325 |
| 5 | 0.001 | 143 | 345 | 322 |
| 5 | 0.005 | 128 | 325 | 321 |
| 11 | 0.001 | 142 | 392 | 355 |
| 11 | 0.005 | 178 | 442 | 390 |
| 21 | 0.001 | 261 | 933 | 612 |
| 21 | 0.005 | 499 | 1288 | 878 |

sdim loads PyMatching only when a shot needs it, for example at the first tie. This took place in 6 of these 56 processes, all at p = 0.005 and d up to 11, and then the process takes about 180 ms longer. The medians don't show this. Without the imports Stim and PyMatching are ready sooner at d = 3, with 2 ms against 5 for the first 1,000 shots.

## Pieces

Each piece can be merged alone. The loop is internal, in modules or names that start with an underscore. No default prediction changes in any of them.

### 1. The loop for union-find (built)

Files: `native/src/sample_decode.cpp` and `native/src/shot_decoder.hpp` (new), `TileSource` in `native/src/poisson_sparse.hpp` and `native/src/poisson_rows.cpp`, the adapter of `Grower` in `native/src/decode_growth.cpp`, `native/CMakeLists.txt`, `native/src/module.cpp`, `sdim/_dem_event_sampler.py` (the lock and the place), `shepherd/src/shepherd/decoders/_sample_decode.py` (new, the call, its split and the leftovers).

The call is `count_errors(sampler, decoder, shots)`. A run shorter than one tile takes the two ordinary calls, because the loop always draws whole tiles.

Limits: a sampler with the native `EventRows`, no `return_fired`, no `correction`. Everything else returns None before a draw, and the caller goes on as today.

### 2. Faster union-find (built)

A and B of the section above, each as a commit of its own, in `Grower` in `native/src/decode_growth.cpp`. They change the default decoder's speed and none of its predictions. Tests: `test_growth_kernel.py`, `test_union_find.py`, `test_union_find_kernel.py`, `test_folded_graph.py`, and the predictions of the parent commit on random models at q = 2, 3, 5 and 65537. `Slider` calls the same growth with a cut and gets A too. The decoder with weights has a growth of its own, so it gets only B. B is for q = 2 and 3.

### 3. The worker (built)

`run_batch` takes the loop for `union_find`, and for `pymatching` after piece 4, from 1,024 shots on. `AnonTaskStats` has to be the same but for `seconds`. `sparse_path_shots` is the number of shots with a large cluster, those of the leftovers included. Tests: `test_collect.py`, `test_worker_sparse.py`, `test_worker_postselect.py` and `test_worker_dtype.py` and the last part of `test_sample_and_decode.py`. In a process that `multiprocessing` started the loop has one thread, because others run beside it.

`none` keeps the old way. It reads no syndrome, so sampling dense rows for it is 1.5 to 3.3 times faster than the loop on one thread.

### 4. Matching at q = 2 (built)

`MatchShots` and `MatchDecoder` in `native/src/decode_match.cpp` are a `ShotDecoder` around `Matcher`. The tables are those of `CompiledMatchingDecoder._near`. Events outside of the graph and detectors that aren't matchable are left out, as in `decode_shots_sparse`. The leftovers go through `_predict_packed`, so PyMatching decodes them in blocks on the calling thread. Limit: at most 64 observables, as for `match_tables_local`.

The loop takes the decoder only where `_certifies` says that the solver pays now. Before that, `run_batch` samples dense rows and decodes them as before, so that the decoder learns its speed as before. A long batch does this in pieces of at least 4,096 shots and asks again after each. A first version decoded these pieces from sparse rows, and small first batches got up to 3.2 times slower, because `decode_shots_sparse` neither merges equal syndromes nor makes its tables as early.

ns for each shot in `run_batch`, surface codes with d rounds, q = 2, later batches of 262,144 shots at d = 3 and 5, 32,768 at d = 11 and 4,096 at d = 21, a quarter of these at p = 0.005, medians of three processes:

| d | p | before | loop, one thread | loop, four threads |
|---|---|---|---|---|
| 3 | 0.001 | 127 | 22 | 8 |
| 5 | 0.001 | 380 | 101 | 27 |
| 5 | 0.005 | 870 | 498 | 156 |
| 11 | 0.001 | 2614 | 1039 | 338 |
| 11 | 0.005 | 9482 | 7499 | 2643 |
| 21 | 0.001 | 23214 | 12272 | 3970 |
| 21 | 0.005 | 131036 | 114687 | 37000 |

Most of the gain on one thread is from the rows. `run_batch` drew dense rows for this decoder and merged equal syndromes, which takes longer than the solver at low p. In the last row the number for four threads is from a later run with the tables already made. The memory of a batch at d = 5 is the same from 1,000,000 to 40,000,000 shots, 37 MB, which is PyMatching itself, loaded for the first tie.

PyMatching takes nearly none of the time. The solver leaves 0 to 0.05 % of the shots at d = 11, and none or one of up to 4,096 shots at d = 21 and 31, for p = 0.005 and 0.01. So neither fewer leftovers nor PyMatching on several threads would help on these codes. us for each shot in the loop, tables made, one run each of 16,384 and 8,192 shots at d = 11, 4,096 and 1,024 at d = 21 and 1,024 at d = 31. The columns ran from left to right with one decoder, so the first one also has its warm-up, and the ratio between them says less about the threads than it seems:

| d | p | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 11 | 0.01 | 30 | 21 | 10 |
| 21 | 0.005 | 158 | 98 | 43 |
| 21 | 0.01 | 654 | 427 | 201 |
| 31 | 0.005 | 1143 | 732 | 397 |

On square and cubic lattices where all weights are equal the solver leaves up to 4 % of the shots, and the loop is still faster than before.

### 5. The way in

One call from a circuit or model with a decoder to the counts, for example for a sampler with a seed. This has public names, so the owner decides on them first.

### 6. Folded models

`Slider` and `MatchSlider` decode a shot from sorted events too. They keep a list of open clusters, which has to become a part of the leftovers. The sampler still draws from the whole model, so its plan grows with the number of passes. A sampler that draws from a folded model is a piece of its own.

### 7. The first decode, and one shot in each call (finding, not built)

ms in a new process, q = 2, p = 0.001, one run each:

| Step | d = 3 | d = 5 | d = 11 | d = 21 |
|---|---|---|---|---|
| import numpy and sdim | 93 | 86 | 87 | 76 |
| import the decoder | 4.6 | 4.5 | 4.4 | 3.8 |
| error model from the circuit | 0.6 | 1.4 | 7.3 | 39 |
| compile the decoder | 0.1 | 0.4 | 0.9 | 4.5 |
| first shot | 0.1 | 0.1 | 0.3 | 1.6 |
| the solver's tables, not made for the first shot | 0.4 | 1.2 | 7.7 | 41 |

The tables aren't part of the first decode, because the decoder makes them only once they pay. The first decode is mostly the imports, and from d = 21 on also the error model.

us for each shot with one shot in a call:

| d | p | now, 2,000 calls | with the tables made | PyMatching's `decode_batch` |
|---|---|---|---|---|
| 3 | 0.001 | 1.0 | 0.9 | 2.0 |
| 5 | 0.001 | 1.3 | 1.1 | 2.4 |
| 11 | 0.001 | 5.3 | 2.6 | 8.1 |
| 21 | 0.001 | 40 | 20 | 50 |
| 21 | 0.005 | 263 | 241 | 350 |

At d = 11 and 21 and p = 0.001 the tables halve the time and pay after about 2,900 and 2,000 calls. At d = 3 and 5 the call itself takes most of the time.

Plan:

1. Count which share of the tables the first 10, 100 and 1,000 shots read. This isn't measured yet, and parts only help if it is small.
2. If it is, make the tables in parts, for blocks of neighbouring detectors at the first shot that reads one. The arrays are allocated whole, and a flag for each block says whether it is made. Predictions must be those of the whole tables, so a test compares them after every shot.
3. Threads may only read finished blocks. The loop makes all blocks before it starts, as now.
4. Look at the imports on their own. They are the largest part up to d = 11, and no change of the decoder helps there.

### Not planned

- Decoding equal syndromes once. The loop decodes each shot. The empty syndrome costs nothing in `Grower`.
- A decoder on the GPU. The tiles and the leftovers would be the same there, and the draw of a tile is already independent of the others.

## Rules for whoever builds this

- Results have to be the same on every platform. No `std::fma`, no floating point in a decision of the loop.
- The code has to compile with MSVC and Clang. MSVC has no `__int128`.
- Run `tests/test_native.py` with each change of `native/`. It reads the sources and takes seconds.
- Don't open the source of other simulators or decoders while you write a kernel.
- Time against the parent commit in alternation and in new processes. The machines drift by up to 20 % between runs.
