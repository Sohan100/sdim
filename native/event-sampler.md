# The native event sampler

This page is for work on the native code of the event sampler. The law and the random streams are in `docs/noise-events.md`, and that page decides when the two differ. No public function uses the sampler yet.

| File | What it does |
|---|---|
| `sdim/_poisson_rates.py` | the sources of a model and their exact rates |
| `sdim/_poisson_tables.py` | the count and choice tables in exact integers |
| `sdim/_poisson_plan.py` | how shots, blocks and words are divided |
| `sdim/_poisson_build.py` | `build_plan`, from a model to an `EventPlan`, in numba |
| `sdim/_poisson_kernel.py` | `EventStream` and the numba kernel for every q |
| `native/src/poisson_build.cpp` | the native builder for prime q, and `make_counts` |
| `native/src/poisson_lanes.hpp` | what the native kernels share: the generator, the choice of source and shot, and the loop over tiles and blocks |
| `native/src/poisson_rows.cpp` | the native kernel at q = 2, `quick_count` and the class `EventRows` for every q |
| `native/src/poisson_rows_q.cpp` | the native kernel at q > 2 |
| `native/src/poisson_out.cpp` | `write_columns`, from bit rows to the arrays of a caller |
| `native/src/poisson_out_q.cpp` | `write_residues`, from rows of residues to the arrays of a caller |

## What may never change for a seed

The row of a shot depends on the model, the seed, the stream number and the number of the shot. `tests/testdata/event_vectors.json` stores rows from the plain reference in `tests/_poisson_reference.py`, and every kernel has to give them. The following is part of that contract.

- The constants in `_poisson_plan.py`, the order of the sources, the cuts between blocks, and the tables.
- The rates, down to their last bit. They come from integers and not from a math library.
- The word that each event reads for its shot, its source and its values.

These may change, since no row depends on them: the instruction set, the threads, the split of shots over calls, the guide, the 32 shots of the shortcut below, the ways to write an output, and the order of the entries of one source at q = 2, where entries are XORed.

## The plan

`build_plan(dem, counts=True)` returns an `EventPlan`. Its docstring has the type of every array. `blocks` has one row for each block, with these columns.

| Column | Content |
|---|---|
| 0 kind | 0 fixed row, 1 line, 2 span, 3 first event |
| 1 every | 1 if the block has one event in every shot |
| 2 values | value steps after each source step |
| 3 first | its first source |
| 4 bits | its choice table has 2^bits cells |
| 5 cell | its first cell |
| 6 count | the smallest count |
| 7 threshold | its first count threshold |
| 8 room | the largest count that the table can give |
| 9 rank | rows of a source |
| 10 row | its first row in `entries`, for blocks with lists |
| 11 width | entries of a source if all have the same number, else 0 |
| 12 entry | its first entry |

Python has these as `B_KIND` to `B_ENTRY`, and both C++ files have them as `kKind` to `kEntry`. The numbers must agree.

`mean` holds the rate of each block in three limbs of 64 bits, the lowest first, in units of 2^-128. The mean number of events in a tile is that times `shots`. With `counts=False` the native builder leaves `counts` and `guide` empty, and columns 6 to 8 are 0. The numba kernel needs the tables, so `EventStream` asks for them when there is no extension.

At q = 2 an entry is the target times 16 plus a mask of the rows of its source that have it. It is `uint32`, or `uint64` for wide models. Otherwise an entry is `uint64`, with the target in the low half and the value in the high half. At odd q the value is multiplied by 2^32 mod q.

`native.poisson_plan` takes a list of mechanisms or a tuple of flat arrays `(probability, first, offset, target, value, table, tables)`. Mechanism i has the generators `first[i]` to `first[i + 1] - 1`, and generator g has the entries `offset[g]` to `offset[g + 1] - 1`. `table[i]` is an index into the list `tables`, or -1. `table` can be None if there are no tables. The function returns None for a model that it leaves to Python.

## The stream

`EventStream(dem, seed, stream, plan, isa)` has these calls. They all go on from the shot where the last call stopped, and they can be mixed.

- `packed(shots)` gives rows of detectors and observables together, as bits at q = 2 and as residues otherwise.
- `sample(shots, dtype, bit_packed, threads)` gives detectors and observables as two arrays.
- `rows(shots)` gives them together as one value for each column.
- `tiles(first, n)` gives whole tiles by number and does not move the stream.

With the extension, `sample` writes straight from the rows of the tiles. At q > 2 this holds for integer types that are at least as wide as a residue of a row. Every other case goes through `packed` and a conversion.

`native.EventRows` holds the arrays of a plan and the key of a stream. `draw(first, n, out, isa)` writes whole tiles. `sample(first, from, to, det, obs, detectors, observables, packed, write, isa)` writes the shots `first + from` to `first + to - 1` of the stream to rows `from` to `to - 1` of the arrays. Threads can call it at the same time for ranges that do not overlap. It keeps the last tile that a call used in part.

## The first shots

`EventRows.sample` has a shortcut for at most 32 shots of a tile that it has not read. `draw_few_rows(plan, tile, first, n, out, isa)` makes the words of all events of the tile, compares their shot fields, and looks up sources and rows for its own shots only. The bytes are those of the whole tile. If a second call wants shots of the same tile, the whole tile is drawn and kept.

`draw_few_rows` needs no count tables. `quick_count(mean, u)` finds the number of events from a sum in doubles, or gives -1 if the word is too close to a threshold. Lemma 1a in `docs/noise-events.md` proves that the number is the one of the table. Its margin of 1e-10 covers every rounding mode and fused multiply-add. A change of the order of its operations needs a new look at the proof. The compiler must not use `-ffast-math`.

After a -1, and before the first whole tile, `make_counts` makes the tables and the guide. This happens while the caller holds the GIL. Other threads can be inside `draw_few_rows` at that time, so it must read the arrays of the constructor only. The test `test_a_few_shots_next_to_whole_tiles_on_other_threads` finds a mistake here when it runs with the address sanitizer.

## The output

`write_columns(rows, stride, n, begin, width, item, out, how, isa)` turns columns of bit rows into values of 1, 2, 4 or 8 bytes, or into packed bits with `item` 0. `how` is one of these.

- `all` writes every value.
- `stream` does the same and sends long rows past the caches. It pays when the pages exist and the array is larger than the caches. Call `write_fence` after the last one.
- `ones` writes only the ones, and the array must be zero before. It pays for arrays above the 512 MiB of the pool, whose pages are new.

## The kernel for q > 2

A row has one residue for each column, in 1, 2 or 4 bytes for q up to 2^8, 2^16 and 2^31. `EventPlanQ` is the plan with q, `nprime` and the number of residues of one value word. `EventRows` has the same calls as at q = 2 and picks the kernel by q.

`draw_tiles` in `poisson_lanes.hpp` is the loop over tiles and blocks. A kernel gives it a function that adds the events of one round to the rows. The count without tables, the few shots and the choice of source and shot are in the loop, so every kernel has them.

An event adds its factor times each entry, mod q. At odd q the values are in Montgomery form, which needs no division. Even q above 2 is never prime and takes a remainder.

Tests compare every instruction set with `event_vectors.json` and with the numba kernel on random models. Run them with the address and undefined behaviour sanitizers after a change.
