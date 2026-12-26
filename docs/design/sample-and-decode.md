# Sampling and decoding in one loop

Part of the [sdim documentation](../../README.md).

This page plans one C++ loop that draws the shots of a detector error model, decodes them and counts the logical errors. It is written so that someone who knows only this repository can build it. "Pieces" at the end has the order of work.

## Goal

The input is an error model, a compiled decoder, a seed and a number of shots. The output is the number of logical errors, or the predictions if the caller asks for them. A task of the loop takes one tile of shots of the event sampler. It draws the errors, makes the syndromes as sparse lists of detectors, decodes each shot and adds to its counts. There are no dense rows, and no array has a length that grows with the number of shots, except the predictions when they are asked for.

Today `run_batch` in `shepherd/src/shepherd/worker.py` does this in three steps, `sample_sparse`, `decode_shots_sparse` and `_wrong`, with NumPy arrays of all shots of the batch between them.

### What to expect

ns for each shot in `run_batch`, union-find at q = 2, surface codes with d rounds and depolarizing noise. Four cores with AVX-512, sampler on up to 4 threads, decoder on one.

| d | p | fired detectors in a shot | draw | decode | compare |
|---|---|---|---|---|---|
| 5 | 0.001 | 1.5 | 27 | 253 | 6 |
| 11 | 0.001 | 19.5 | 124 | 2812 | 6 |
| 21 | 0.001 | 145 | 734 | 25044 | 6 |
| 11 | 0.005 | 92 | 441 | 33750 | 5 |

Decoding is 90 to 98 % of the time. So on one thread the loop can save at most about 10 %. It is worth building for two other reasons. All of the work runs on every thread without a step in Python between, and the memory stays fixed. A piece that makes one thread much faster has to change the decoder, not the loop.

`collect` already has one process for each core. There the loop saves memory and little time. The gain in time is for calls in one process.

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
| `none` | yes, it predicts 0. It is the only decoder at composite q today | nothing |
| `pymatching` at q = 2 | the exact matcher in `match_kernel.hpp` | Shots that it leaves, among them all ties, go to PyMatching |
| `pymatching` at q > 2, `pymatching_keppens` | no | They run as today |
| Folded decoders | later, piece 5 | |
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
    // With the GIL, before any draw of these tiles. Makes the count tables.
    virtual void prepare(int64_t first_tile, int64_t tiles) = 0;
    // Appends the rows of one whole tile. From any thread, without the GIL.
    virtual void draw(int64_t tile, int64_t detectors, int64_t columns, Isa isa, SparseOut& out) = 0;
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

## Pieces

Each piece can be merged alone. All of it is internal, with names that start with an underscore, and off until piece 4. No default prediction changes in any of them.

### 1. The loop for union-find

Files: `native/src/sample_decode.cpp` and `native/src/shot_decoder.hpp` (new), `TileSource` in `native/src/poisson_sparse.hpp` and `native/src/poisson_rows.cpp`, the adapter of `Grower` in `native/src/decode_growth.cpp`, `native/CMakeLists.txt`, `native/src/module.cpp`, `sdim/_dem_event_sampler.py` (the lock and the place), `shepherd/src/shepherd/decoders/_sample_decode.py` (new, the call, its split and the leftovers).

Done when the test above passes, a run of 1 shot isn't slower than today by more than 5 %, and the memory of a run with 100 times the shots is the same.

Limits: a sampler with the native `EventRows`, no `return_fired`, no `correction`. Everything else returns None before a draw, and the caller goes on as today.

### 2. The worker

`run_batch` asks the loop first if a private switch of the worker is on. `AnonTaskStats` has to be the same but for `seconds`. `sparse_path_shots` is the number of shots with a large cluster, those of the leftovers included. Tests: `test_collect.py`, `test_worker_sparse.py`, `test_worker_postselect.py` and `test_worker_dtype.py` with the switch on and off. In a worker process the loop has one thread.

### 3. Matching at q = 2

A `ShotDecoder` around `Matcher`. The tables are those of `CompiledMatchingDecoder._near` or `_local`, and the leftovers go through `_predict_packed`. Before the draw, events outside of the graph and detectors that aren't matchable are left out, as in `decode_shots_sparse`. The decoder chooses its tables by the time of earlier blocks, and that choice stays in Python between two calls of the loop. PyMatching has to be installed for its tests. Limit: at most 64 observables, as for `match_tables_local`.

### 4. The way in

One call from a circuit or model with a decoder to the counts, and `collect` with the switch on by default. This has public names, so the owner decides on them first.

### 5. Folded models

`Slider` and `MatchSlider` decode a shot from sorted events too. They keep a list of open clusters, which has to become a part of the leftovers. The sampler still draws from the whole model, so its plan grows with the number of passes. A sampler that draws from a folded model is a piece of its own.

### Not planned

- Decoding equal syndromes once. The loop decodes each shot. The empty syndrome costs nothing in `Grower`.
- A decoder on the GPU. The tiles and the leftovers would be the same there, and the draw of a tile is already independent of the others.

## Rules for whoever builds this

- Results have to be the same on every platform. No `std::fma`, no floating point in a decision of the loop.
- The code has to compile with MSVC and Clang. MSVC has no `__int128`.
- Run `tests/test_native.py` with each change of `native/`. It reads the sources and takes seconds.
- Don't open the source of other simulators or decoders while you write a kernel.
- Time against the parent commit in alternation and in new processes. The machines drift by up to 20 % between runs.
