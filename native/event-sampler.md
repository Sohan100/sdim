# The native event sampler

This page is for work on the native code of the event sampler. The law and the random streams are in `docs/design/noise-events.md`, and that page decides when the two differ. The DEM samplers use it when `sdim._streams.EVENTS` is true, through `sdim/_dem_event_sampler.py`.

| File | What it does |
|---|---|
| `sdim/_poisson_rates.py` | the sources of a model and their exact rates |
| `sdim/_poisson_tables.py` | the count and choice tables in exact integers |
| `sdim/_poisson_plan.py` | how shots, blocks and words are divided |
| `sdim/_poisson_build.py` | `build_plan`, from a model to an `EventPlan`, in numba |
| `sdim/_poisson_kernel.py` | `EventStream` |
| `sdim/_poisson_draw.py` | the numba kernel for every q, imported at the first draw without the native one |
| `sdim/_poisson_rows.py` | the native rows of a model without the arrays of a plan |
| `native/src/poisson_build.cpp` | the native builder for prime q, and `make_counts` |
| `native/src/poisson_new.cpp` | `event_rows_of_model`, the `EventRows` of a model in one call |
| `native/src/poisson_lanes.hpp` | what the native kernels share: the generator, the choice of source and shot, and the loop over tiles and blocks |
| `native/src/poisson_rows.cpp` | the native kernel at q = 2, `quick_count` and the class `EventRows` for every q |
| `native/src/poisson_rows_q.cpp` | the native kernel at q > 2 |
| `native/src/long_rows.cpp` | `LongRows`, sets with many entries as rows of residues at q > 2, for this sampler and the forward frame sampler |
| `native/src/poisson_out.cpp` | `write_columns`, from bit rows to the arrays of a caller |
| `native/src/poisson_out_q.cpp` | `write_residues`, from rows of residues to the arrays of a caller |

## What may never change for a seed

The row of a shot depends on the model, the seed, the stream number and the number of the shot. `tests/testdata/event_vectors.json` stores rows from the plain reference in `tests/_poisson_reference.py`, and every kernel has to give them. The following is part of that contract.

- The constants in `_poisson_plan.py`, the order of the sources, the cuts between blocks, and the tables.
- The rates, down to their last bit. They come from integers and not from a math library.
- The word that each event reads for its shot, its source and its values.

These may change, since no row depends on them: the instruction set, the threads, the split of shots over calls, the guide, the 32 shots and the 4 tiles of the shortcuts below, the ways to write an output, and the order of the entries of one source at q = 2, where entries are XORed.

## The plan

`build_plan(dem, counts=True)` returns an `EventPlan`. Its docstring has the type of every array. `blocks` has one row for each block, with these columns.

| Column | Content |
|---|---|
| 0 kind | 0 fixed row, 1 line, 2 span, 3 first event |
| 1 every | 1 if the block has one event in every shot |
| 2 values | value steps after each source step |
| 3 first | its first source |
| 4 many | its number of sources, plus 2^32 times the cells of its table of classes, which are 0 for one class |
| 5 cell | the first of its words in `cells`, or -1 if every candidate stays |
| 6 count | the smallest count |
| 7 threshold | its first count threshold |
| 8 room | the largest count that the table can give |
| 9 rank | rows of a source |
| 10 row | its first row in `entries`, for blocks with lists |
| 11 width | entries of a source if all have the same number, else 0 |
| 12 entry | its first entry |

Python has these as `B_KIND` to `B_ENTRY`, and both C++ files have them as `kKind` to `kEntry`. The numbers must agree.

`cells` has two parts. The first is a list of words, 0 to fill up to an even number after each piece. A block with a column 5 of at least 0 has one word for each source, the largest rest of a word with which a candidate stays. Then a block of several classes has one word for each cell, the first source of the class plus 2^32 times the number of its sources. The second part has the choice tables of the first events, with threshold and alias of a cell side by side.

The kernels drop a candidate that does not stay in one of two ways. In a block at q = 2 with a width they set its coefficients to 0, so that it flips nothing. In any other block they close the gaps, with compress instructions under AVX-512, and `which` has the number of each event in its round.

`mean` holds the rate of each block in three limbs of 64 bits, the lowest first, in units of 2^-128. The mean number of candidates in a tile is that times `shots`. With `counts=False` the native builder leaves `counts` and `guide` empty, and columns 6 to 8 are 0. The numba kernel needs the tables, so `EventStream` asks for them when there is no extension.

At q = 2 an entry is the target times 16 plus a mask of the rows of its source that have it. It is `uint32`, or `uint64` for wide models. Otherwise an entry is `uint64`, with the target in the low half and the value in the high half. At odd q the value is multiplied by 2^32 mod q.

`native.poisson_plan` takes a list of mechanisms or a tuple of flat arrays `(probability, first, offset, target, value, table, tables)`. Mechanism i has the generators `first[i]` to `first[i + 1] - 1`, and generator g has the entries `offset[g]` to `offset[g + 1] - 1`. `table[i]` is an index into the list `tables`, or -1. `table` can be None if there are no tables. A model that holds a `TableStore` gives a pair instead: the first five of these arrays, and the five of `TableStore.table_arrays`. `native/src/poisson_tables.hpp` then makes the sources of the tables in the same integers as `table_parts` and `choice_table` of Python, and the plan has the cells of the choice tables, `choices` and `factors` too. Python gives the rates that `exact_rate` does not settle, such as that of probabilities with a sum just below 1. A table whose probabilities need more than 126 bits after the point leaves the whole model to Python. The function returns None for a model that it leaves to Python.

`native.event_rows_of_model` makes the `EventRows` of a `ModelStore` in one call. `native.event_rows_of_list` does it for a list of plain mechanisms and also returns a copy of the list as bytes, with 32 bits for each integer. The sampler keeps the copy, so a later change of the list does not reach it. `unpacked_columns` makes the arrays of a store from it when a call needs the default walk. A list with a table, or with anything else than floats and ints of these sizes, takes the longer way, where the default walk is made at once and reports its own errors.

The builder needs the exact rate only for the largest rate of a class. `close_rate` gives the others from below, with an error below 2^34 units of 2^-128, in about a third of the time. The class of a source and the first 64 bits of its rate are the same for the exact rate unless a carry crosses a limb or a word boundary. The builder tests for that and then takes the exact rate, so the plan has the same bits as the one from Python. The argument `doubt` of `poisson_plan` widens the margin for the tests. From 2^62 on it turns `close_rate` off.

## The stream

`EventStream(dem, seed, stream, plan, isa)` has these calls. They all go on from the shot where the last call stopped, and they can be mixed.

- `packed(shots)` gives rows of detectors and observables together, as bits at q = 2 and as residues otherwise.
- `sample(shots, dtype, bit_packed, threads)` gives detectors and observables as two arrays.
- `rows(shots)` gives them together as one value for each column.
- `tiles(first, n)` gives whole tiles by number and does not move the stream.

`threads` is an upper limit, also when it is given. Without it the limit is the thread count of numba. A call with less than about 1 ms of estimated work runs on the calling thread, and a longer one uses at most one thread for each 0.3 ms, since starting threads for less costs more than it saves. The rows are the same for every number of threads.

With the extension, `sample` writes straight from the rows of the tiles. At q > 2 this holds for integer types that are at least as wide as a residue of a row. Every other case goes through `packed` and a conversion.

`native.EventRows` holds the arrays of a plan and the key of a stream. `draw(first, n, out, isa)` writes whole tiles. `sample(first, from, to, det, obs, detectors, observables, packed, write, isa)` writes the shots `first + from` to `first + to - 1` of the stream to rows `from` to `to - 1` of the arrays. Threads can call it at the same time for ranges that do not overlap. It keeps the last tile that a call used in part.
`sample_new(first, n, dtype, detectors, observables, packed, isa)` makes the two arrays itself, which saves most of the time of a small call. It gives None, and draws nothing, for shots of more than one tile, for arrays of 64 KiB or more and for a type that `sample` does not write. `EventDemSampler.sample` tries it for every call of up to 1,024 shots.

## Parts that are written later

A plan of `event_rows_of_model` or `event_rows_of_list` has its blocks when the call returns, but not yet the contents of `cells`, `entries` and `entry`. `BlockParts` writes them once, under a lock. A draw of a few shots asks for the cells of the blocks that have an event in its shots, and for the entries of the sources of these events. Any larger draw asks for everything first, and the sources of the model are freed then.

A thread that writes the cells may not hold the GIL, so it cannot call Python for a rate. `plan_arrays` therefore makes each rate exact before it returns, if a cell depends on the difference.

## The first shots

`EventRows.sample` has a shortcut for at most 32 shots, and at most half, of a tile that it has not read. `draw_few_rows(plan, tile, first, n, out, isa)` makes the words of all events of the tile, compares their shot fields, and looks up sources and rows for its own shots only. The bytes are those of the whole tile. If a second call wants shots of the same tile, the whole tile is drawn and kept. The tile after a kept one is drawn whole at once, since small calls then go through the tiles in turn.

The first 4 tiles that `EventRows.sample` draws whole do not use count tables either, since the tables of a small model take longer to make than its rows. `draw_event_rows` then gets a plan with a null guide. It gives false if a number of events needs a table. `sample` makes the tables in that case, after it has let go of its lock, and writes the whole call again. `draw` always makes them.

`draw_few_rows` needs no count tables. `quick_count(mean, u)` finds the number of events from a sum in doubles, or gives -1 if the word is too close to a threshold. Lemma 1a in `docs/design/noise-events.md` proves that the number is the one of the table. Its margin of 1e-10 covers every rounding mode and fused multiply-add. A change of the order of its operations needs a new look at the proof. The compiler must not use `-ffast-math`.

After a -1, and before the first whole tile, `make_counts` makes the tables and the guide. This happens while the caller holds the GIL. Other threads can be inside `draw_few_rows` at that time, so it must read the arrays of the constructor only. The test `test_a_few_shots_next_to_whole_tiles_on_other_threads` finds a mistake here when it runs with the address sanitizer.

## The output

`write_columns(rows, stride, n, begin, width, item, out, how, isa)` turns columns of bit rows into values of 1, 2, 4 or 8 bytes, or into packed bits with `item` 0. `how` is one of these.

- `all` writes every value.
- `stream` does the same and sends long rows past the caches. It pays when the pages exist and the array is larger than the caches. Call `write_fence` after the last one.
- `clear` first clears a row of more than 4,096 bytes and then writes only the values that are not zero, if there are few. A row with many goes around the caches as with `stream`. `write_of` in `sdim/_backend.py` takes it for arrays of 4 to 64 MiB whose pages exist. There it took less than half the time of `stream` for the rows of a code.
- `ones` writes only the ones, and the array must be zero before. It pays at q = 2 for values of 4 and 8 bytes in arrays above the 512 MiB of the pool, whose pages are new. Smaller values are faster with `all`, by 17 to 30 percent for bytes.

## The kernel for q > 2

A row has one residue for each column, in 1, 2 or 4 bytes for q up to 2^8, 2^16 and 2^31. `EventPlanQ` is the plan with q, `nprime` and the number of residues of one value word. `EventRows` has the same calls as at q = 2 and picks the kernel by q.

`draw_tiles` in `poisson_lanes.hpp` is the loop over tiles and blocks. A kernel gives it a function that adds the events of one round to the rows. The count without tables, the few shots and the choice of source and shot are in the loop, so every kernel has them.

An event adds its factor times each entry, mod q. At odd q the values are in Montgomery form, which needs no division. Even q above 2 is never prime and takes a remainder.

### Sources of 2 to 4 rows

Such a source is read a second time as a small matrix. `make_grid` gives every source of a block one record of the same size, with the targets first and then the values, row by row. An event is then a product of its factors with this matrix, one reduction, and a fixed number of additions. The processor can predict all its branches. For q up to 128 the values are bytes, the sum of four products fits in 16 bits, and the reduction uses floor(65536 / q). Above that a record has values of 32 bits in Montgomery form, and one Montgomery reduction takes the sum of all products.

A record has room for 4, 6, 8 or 16 targets. The free places have other columns near the targets, with the value 0. A target must not appear twice, since the second addition would then wait for the first.

The records cost time to make, about as much as 2.5 events of each source for q up to 128 and 6 events above. `grid_tiles` finds the number of tiles from which this pays, and `EventRows` makes the records at the first call that needs them. The rows are the same with and without them.

### Sources with long rows

In a dense model a source has entries in a large part of the columns. `LongRows` keeps such a set as a row with one residue for each column, if it has at least 16 entries and one for each 4 columns. The kernel collects the additions of these rows for the shots of a tile and then takes shot after shot. It adds up the products in lanes of twice the size and reduces a lane only when the next product might not fit. All other sources keep their entries. The rows of a shot are the same either way, and `tests/test_long_rows.py` compares them. At q = 2 `BitRows` in `poisson_rows.hpp` does the same with rows of bits, which it XORs.

### Why no bit planes at q = 3

A prototype added the same events to a tile of bytes and to one with 2 bits for each residue, and wrote the output from both. The small tile was 9 to 14 percent faster for bytes at d = 11 and 21, up to 5 percent slower for int64 there, and slower at d = 5. Most of the gain was that a smaller tile is cleared faster. Bytes reach the same time when the rows are cleared right after they are written, but in the real kernel this changed no time, since memory limits large outputs. So the tile has bytes at every q up to 256.

### Output

`write_residues` in `poisson_out_q.cpp` widens the residues of a row to the type of the output with AVX2 or AVX-512. Long rows of a large array go around the caches if its pages were used before. In arrays with new pages it writes every value, since looking for the values that are not zero took up to twice the time there.

### The builder

Most of the time of a first shot is the plan, and most of that is reading the Python objects of the model. The builder does the rest as follows.

- Most mechanisms have at most 8 entries, all 1 or q - 1. Their shape is the order of the targets, the signs and the ends of the rows. A surface code has 96 shapes at every distance. `Residues` keeps the reduced rows of each shape, so later mechanisms of the shape need no elimination. It is kept for the next plan on the same thread, as long as q is the same.
- `choice_weights` adds the shares of the rates in fixed point with 63 bits below the point. Each share is less than 4 units too small. Where the error could change a floor, the sum of the rates decides, in whole numbers.

### Tests

Tests compare every instruction set with `event_vectors.json` and with the numba kernel on random models. Run them with the address and undefined behaviour sanitizers after a change.
