# Sampling on a GPU

Part of the [sdim documentation](../../README.md).

This page plans the GPU code of the event samplers. The draws are those of [noise-events.md](noise-events.md), [frame-events.md](frame-events.md) and [measurement-records.md](measurement-records.md), so a seed gives the same bytes on a GPU and on the CPU. The code is private and nothing in sdim calls it yet. It has only run on a stand-in for a GPU so far, and every GPU time on this page is an estimate.

## What runs where

| Work | Where |
|---|---|
| Models, circuits, rates, blocks, count tables, the search for relations | CPU, as today. The arrays go to the GPU once |
| Number of candidates of each tile and block, from the count table | GPU, one work item for each pair |
| Source, shot and value of each candidate, and the row that it adds | GPU, one work item for each of the 8 lanes of a pair |
| Tiles that a call takes in part, at its start or end | CPU |
| Types and bit order of the arrays of the caller | CPU, from packed rows |

No kernel has floating point. `quick_count` uses doubles, so it stays on the CPU, and the kernels always read the count tables.

An event at $q = 2$ is an atomic XOR of a 32-bit word. At $q > 2$ it is an addition mod $q$ with compare and swap, and a row has its final 1, 2 or 4 bytes for each value. Both commute, so the order of the work items does not show (Lemma 6 of [frame-events.md](frame-events.md)). A first event needs the smallest candidate number of its source and shot. One launch writes the numbers to a hash table with an atomic minimum, and the next launch reads it.

`sdim/_gpu_frames.py` turns the table of a circuit into the arrays of an error model, where a noise gate is a source and its rows are what the X and Z of its qudits reach. So circuits take the same kernels with $D = 1$, and three more in `frames.cpp` for first events, fills and constants. The table comes from the numba twin of the frame sampler, which has it as arrays. Circuits with a detector that is not linear in the records stay on the CPU.

## Measurement records

`sdim/_gpu_records.py` draws the records of circuits at prime $q$, from the relations of [measurement-records.md](measurement-records.md). The values of a record for all shots of a piece lie together as a column, so one operation at $q = 2$ handles 64 shots. A piece is drawn as follows.

1. The kernels for circuits add the noise. They write $D_j$ to the column of the record that relation $j$ gives, since an event can step through columns as well as through rows.
2. One work item for each lane, each 64 shots and each 1,024 fills writes the fills to the columns of the random records.
3. The relations are sorted by levels. One of level $k$ reads records of lower levels only, so one launch takes a whole level. A work item takes 64 shots of a relation at $q = 2$ and 16 at odd $q$. It adds the terms and the constant to the column.
4. The last launch turns the columns into packed rows.

A surface code has as many levels as rounds. At $d = 21$ there are 19,362 relations in 21 levels.

**Rounds.** The rounds of a memory give the same relations and the same noise again, with records that have moved. `sdim/_gpu_folds.py` finds them in the arrays. The GPU gets one round, how many sources or relations it has and how far the records move. Each term has a bit that says whether it moves, since some records stay. A work item finds its round with a binary search and a division. The table has these sizes in bytes for $d = 5$.

| $q$ | Rounds | Relations | Relations that are kept | Their arrays | Arrays of the noise |
|---|---:|---:|---:|---:|---:|
| 2 | 30 | 1,490 | 123 | 3,472 | 49,092 |
| 2 | 1,000 | 48,050 | 123 | 3,472 | 143,456 |
| 3 | 1,000 | 48,050 | 123 | 3,472 | 134,064 |

Three things still grow with the rounds. The count tables have about 100 bytes for each round here, since there are more blocks. Each random record has 4 bytes for its place, which matters for circuits with new random outcomes in every round. The columns are as long as the output. The CPU also still makes the whole arrays before it folds them. Noise whose rates differ from round to round is not folded, and neither are the detectors of circuits yet, although `with_rounds` does it for those without fills and constants.

For ordinary record streams the immutable plan inputs travel in two
groups, one for the events and one for the relations. Each uses one
device allocation and one synchronous host-to-device transfer. Packing
8-byte columns first and then 4-byte columns preserves each alignment.
The byte budget is the sum of the original allocations, with the same
minimum of eight bytes for each array. A group above 1 MiB, a nonstandard
array, a replaced copy function or an allocation that cannot fit uses
the separate copies. Errors from a transfer still propagate. The staging
buffer is local and the device memory lives only with that stream.

**Dense circuits.** If the relations have too many terms, the CPU draws the records as frames with fills. Record $c$ is then $m_c = r_c + D_c + \sum_f a_{cf} u_f$ with the reference $r_c$, the noise $D_c$ and fills $u_f$. This is a relation of level 0 that reads fills, so the fills get columns of their own and the kernels above do the rest. One more kernel writes these fills in the order in which the frame sampler draws them. The first shot of a seed is another one, as in [measurement-records.md](measurement-records.md). The CPU works out its difference, and the GPU adds it to the row. This needs a version of sdim whose CPU sampler has these fills, and `dense_plan` raises an error in others. It also needs the table of the frame sampler, which has a limit for its size. A circuit with 400 qudits, 40 layers of gates and 4 rounds of measurements is over it.

Composite $q$ stays on the CPU. A private record plan can omit RESET
columns from its output while retaining any needed internally.

A measured-only qubit plan without random or hidden records can collapse
short XOR dependencies before upload. The noise blocks, order of the
sources, shot tiles and seeds are unchanged. Each expression starts with
its own noise column and constant. XORing in earlier expressions cancels
duplicate terms. A column read by another expression and written by its
own uses a separate noise slot. All inputs then remain readable for the
entire kernel. A row with no net dependency or constant uses its original
noise directly. This saves a launch per omitted level.

The compiler limits this to 256 output bits, at most eight input terms
per output on average, and masks of at most 24 bits including the
constant. Nontrivial expansions need at least four levels and at most
16 bits per output on average. At most one extra column per output
is allowed, adding up to 32 KiB per 1024-shot tile to the existing
piece budget. Wider expressions, random fills, hidden RESETs, qudits
above dimension two and the default full records retain the level order.
For such a one-level binary plan, the noise table stays in its original
source order if its variable arrays occupy at most 4 KiB in total.
This bounds the possible extra upload by 4 KiB and avoids searching
for repeated periods. The same event kernels accept both table layouts.
Block order, count thresholds, random indices and row bytes are unchanged.

For one plain block of qubit noise, the measured-only planner can
reuse the native gate and rate information. A local backwards sweep
finds the columns reached by each X or Z error. The GPU still takes
the same masks, zero padding, count tables and seed positions. The
sweep is bounded to 65,536 places and returns at most 4 KiB of
offsets, choices and mask entries. A first-event table, nonuniform
sources, a fill, a replaced reader or a larger plan keeps the usual
array builder. There is no retained native table or shared device state.

For a record request of at most 4 MiB of host rows, one piece can
hold the complete transfer if it fits the same tile and memory limits
and needs no table of first events. One aligned device allocation holds
columns, rows and 32-bit counts in that order. The stream copies the
rows into a single pinned host buffer. A checked wait precedes
reading the rows, and the interrupt drain protects their lifetime.
A larger request, fragmented allocation or first-event table keeps
the two pinned pieces. No buffers live past their stream.

## xDEM sampling

The private sampler in `sdim/_gpu_xdem.py` preserves the encoding of the
input model. Binary lines and residue tables have different random streams
even at dimension 2. Both kernels share a binary elimination over packed words.

| Input | Arrays sent by the host | Work on the device |
|---|---|---|
| Binary lines | Targets, exponents, X fields, images and gauges, the lines that fired in each shot in file order and one shared seed pool for integer seeds up to 128 bits or a PCG64 state per 256 shots | One item per shot composes the lines, solves for the shift and reduces the coins in pivot order. One item per block reads the high bit of each random byte, low byte first, and sets the pivots. Plain files need only the first launch. |
| Residue tables | Probability bins and integer cutoffs, packed generators and alias tables, chain positions, signs, gauges and images, one xoshiro256** state per 256 shots | One item owns a block. It visits candidates in the CPU order, draws coefficients, adds chain totals, and draws each gauge coin at its first use in the shot. All products of residues fit in 62 bits. |

For binary lines the host draws binomial subsets with NumPy once for the whole
call. For residue tables it finds the boundaries between geometric skips with
the CPU sampler's rounded logarithm. The GPU compares the top 53 bits
of a draw with those boundaries. No device logarithm or floating point
product can change which candidate is next. For odd q the host multiplies
the image and gauge entries by `R = 2^32` and the rotation constant by
`R^3`, all modulo q. A Montgomery product removes one factor of R. This
keeps integer division and remainder out of the device code.

The private entry point `sdim_qxdem_sparse` takes a list of touched chain
positions in its scratch space. It sorts up to 16 entries and scans the
totals for longer lists. A position whose entries cancel still splits
a run, preserving the order of gauge draws. For each 256-shot block the
list adds 8 bytes per axis. At $q = 2$ the reduction uses only active
gauge columns, but scratch is reserved for all columns used by the model.
The new name makes a mismatched host and PTX fail at kernel lookup,
before either can use the wrong scratch layout.

For a plain xDEM firing, budget roughly 15 instructions plus 10 per
target. A candidate from a residue table uses about 15 instructions for a random word
and about 10 per comparison in the skip search, plus the coefficient
draws, row additions and rotations. These are estimates before compiling.
The number of gauge operations depends on the model and the fired lines.
Pieces end at block boundaries so changing their size cannot move a
draw. Only the result rows travel back. The host splits detectors from
observables, selects shots and writes the requested type or bit order.

### Direct packed output for plain binary lines

A packed detector-only draw can use `sdim_xdem_packed_lines`. The CPU
draws the very same firing subsets once. It sends four arrays of 64-bit
integers. Line `i` flips the targets `t_idx[t_ptr[i]:t_ptr[i+1]]` in each
shot of `hits[first[i]:first[i+1]]`. No sorting or transpose is needed.
Rotations, gauges, observables and residue tables keep the other kernels.

Normally the launch has as many workers as shots. Each line has the smallest power
of two lanes that gives at least that many line and lane pairs in total.
Worker `w` takes pair `w`, then `w + shots` if it exists. Lane `k` visits
firings `k`, `k + lanes` and so on within its line. This visits each firing
once even for an odd number of shots. Budget about 15 integer or
load instructions per pair, 10 per firing and 10 plus a 32-bit atomic XOR
per target, before compiling. Empty lanes still cost the pair setup.

For 1,024 to 16,383 shots with 8,192 to 65,536 lines and at least
four lines per shot, the detector-only kernel gives each line one
worker. The host validates firing IDs against the actual shot count
before setting the launch size. The detector-only kernel uses that size
as a work stride. The two-plane kernel also uses it to address the
observables, so that kernel always retains the true shot count.

If the detector count is divisible by eight and the joined output fits
in 1 MiB, the same short draw can append packed observable bytes to
each detector row. One download then supplies two independently owned
contiguous arrays. Detector padding would shift the observable bits,
so all other readouts keep their previous layouts.

Rows have exactly `ceil(detectors / 8)` bytes, low bit first. A target in
shot `s` toggles the bit at `8 * s * row_bytes + target`. The zeroed device
buffer ends on a whole 32-bit word. Atomic XOR preserves all bits of other
shots sharing that word, and duplicate flips cancel in any order. Only
the requested bytes come back. Padding bits stay zero. Selection follows
the transfer, on the CPU.

The host checks ordinary arrays, ranges, sparse sizes and available memory
before the launch. Small draws, replaced grouping functions and unsupported
layouts keep the grouped path. Both paths use the same stream ownership,
memory limit and final wait. A failed allocation or device memory retry
can reuse the original firing arrays without drawing another random number.

For packed binary files with detectors and observables, the companion
`sdim_xdem_packed_readout` kernel also takes the number of observables.
The four uploaded arrays and the division of work are the same. Detector
rows fill the first `shots * ceil(detectors / 8)` bytes. Observable rows
start at the next byte, with `ceil(observables / 8)` bytes per shot.
A target at or above the detector count selects the second region and
subtracts that count. Allow roughly five extra integer instructions per
target for the comparison and address selection. The two regions may
share an atomic word at their boundary. A single wait precedes two
synchronous downloads into independently owned arrays, detectors first.
A memory retry discards both outputs and reuses the same firings. The
host applies detector postselection to both arrays only after both copies
have succeeded. The separate kernel name keeps older PTX from accepting
the longer argument list.

For repeated packed draws of a compact ordinary binary file, the model
can normally keep one idle device allocation of at most 2 MiB. For the
direct kernels on files with at least 4,096 lines, **one** model per
device can retain a larger block. Its limit is the smallest of 16 MiB,
1/64 of total device memory and 1/32 of free memory at admission.
The device holds only a weak reference. Other models never borrow the
pointer. A first draw retains no allocation.
Each later call checks the device, context and size limits, refreshes
its inputs, zeros its output and uses a new stream. The free-memory
budget applies **before allocation**, including growth and concurrent
draws that need another block. A complete draw fitting a block already
reserved by this model can reuse it without querying free memory. That
block already counts as used. Its size cannot grow on this path. The
device lock gives one draw exclusive use, even when another thread or a
signal handler calls the sampler. A draw returns its buffer to the model
only after the copies and stream cleanup succeed. An error discards that draw's buffer. The model releases
idle memory on serialization or destruction. Copies have no GPU state.
No registry keeps a model alive. All other formats retain their original
memory policy.

For 4,096 or more lines, a buffer may keep a validated 256 KiB to 1 MiB
prefix containing the target offsets and target IDs. An immutable host
copy records the exact bytes sent. A matching layout and a byte comparison
of **both** current arrays are required before skipping that part of the
transfer. Comparing the full contiguous buffers in place avoids a second
temporary copy. Every overwrite invalidates the snapshot first. The firing
ranges and IDs are always checked and uploaded again.

For an ordinary packed file of 128 to 4,095 lines, repeated draws of
2 to 1,024 shots can prepare the hit IDs and line offsets in one native
host call. The call starts from the private child generator's PCG64
state, performs the same short-batch count, hit and collision draws,
and returns both arrays and the full next state. The model retains no
part of that state. A buffered word at entry, an uncertain count,
a replacement hook or a failed check against the installed NumPy keeps
the ordinary path. Device kernels and their memory policy are unchanged.

For 2 to 12,000 shots and 4,096 to 131,072 lines, the model's GPU slot
can also hold one immutable host index of repeated probabilities, one
byte per line plus at most 64 rates. The CPU sampler's own index stays
separate. The native count draw checks the current rates on every use.
A declined draw consumes no random numbers. Neither cached object
contains generator state, a result or an alias of the input.

## Calls, memory and errors

- **Pieces.** A call is cut into pieces of whole tiles, at most 256 MiB and an eighth of the free memory. Two pieces are under way at a time. The CPU uses the rows of one while the GPU draws the other.
- **Full memory.** If an allocation fails, the piece is halved, down to one tile of at most 512 KiB of rows. The results below do the same if their arrays do not fit next to the rows, and then start again. After that the call raises `GpuMemoryError`, which is also a `MemoryError`.
- **Ctrl+C.** Python looks for signals between two pieces. The call waits for the pieces under way before it frees or reuses their memory. The stream moves on only when a call has succeeded. A stream that was closed raises `ValueError`.
- **No driver or no GPU.** `available()` is false and `why_not()` has the reason. A call that asks for a GPU raises `GpuError` with it.
- **Fork.** CUDA does not work in a process that was forked after `cuInit`. sdim compares process numbers and raises an error that says so.
- **Results.** `GpuEventStream` in `sdim/_gpu_events.py` gives the arrays of the CPU, packed rows on the host, and rows that stay on the GPU. These have `__cuda_array_interface__`, so CuPy reads them without a copy. DLPack needs a structure with a callback in C, so it waits until somebody needs it.
- **Results without a copy of the rows.** The kernels of `results.cpp` read the rows and make small arrays: in how many shots each column is not zero, the observables of the shots in which no detector of a chosen set is not zero, and the detectors that are not zero as a sorted list for each shot. A shot is a string of consecutive bytes, so these kernels, and later a decoder, read one shot without a transpose. A list takes two launches, one for the sizes and one for the entries.

## How it is built and tested

`sdim/_gpu.py` loads `libcuda.so.1` or `nvcuda.dll` with `ctypes` when it is first asked. The driver has a C interface, so this needs no toolkit, no dependency and no code in the extension. Kernels are PTX text in `sdim/_gpu_ptx`, which the driver compiles for its GPU. `native/src/gpu/build.py` makes it with clang from the C++ in `native/src/gpu`, and it is in the repository, so no build of sdim needs clang or `nvcc`.

clang writes PTX 7.0, which drivers from r445 on accept. `nvcc` 13.5 writes PTX 9.5, which needs r620. The target is sm_75, and `ptxas` 13.5 accepts the files for sm_75, sm_80, sm_90 and sm_120.

The tests need no GPU. A test without clang compares the hash of the C++ sources with the one in the first line of each PTX file. `tests/gpu/driver.cpp` is a stand-in for the driver that runs the kernels in loops, in order or shuffled, on one or several threads. The kernels come from two places: the C++ source, and the PTX file itself, which `tests/gpu/ptx_to_c.py` turns into C. Both give the stored rows of `event_vectors.json` and those of the CPU on random models at 13 values of $q$ from 2 to 2147483629. A real GPU still has to show that its driver takes the PTX, that the bytes are equal there, and how fast it is.

## What it can gain

The counts are from rotated surface codes with $r = d$ and noise of 0.1 percent. We ran the PTX with counters and found 178 instructions for a candidate at $q = 2$ and 335 at $q = 3$, for $d = 21$. The estimate for an A100 divides counts by peak rates from the documents below: 19.5 T integer operations, 1555 GB/s of memory and 31.5 GB/s of PCIe. A 64-bit instruction counts as two operations, and an atomic as 64 bytes read and 64 written. Real kernels stay below peak rates, so expect longer times. The CPU was measured on one thread of a Xeon at 2.1 GHz with AVX2, with the arrays of the caller written. The column for 64 threads divides this by 64, which no real CPU reaches.

Times are nanoseconds for a shot.

| $q$, $d$ | Bytes of a row | Candidates | CPU, 1 thread, measured | CPU, 64 threads, divided | GPU, rows stay there, estimate | GPU, rows copied to the host, estimate |
|---|---:|---:|---:|---:|---:|---:|
| 2, 3 | 4 | 0.23 | 3.7 | 0.06 | 0.03 | 0.13 |
| 2, 11 | 166 | 11.9 | 92 | 1.4 | 2.2 | 5.3 |
| 2, 21 | 1,156 | 83 | 890 | 14 | 16 | 37 |
| 2, 51 | 16,576 | 1,187 | 33,500 | 520 | 240 | 530 |
| 3, 3 | 25 | 0.21 | 8.2 | 0.13 | 0.08 | 0.8 |
| 3, 11 | 1,321 | 11.5 | 280 | 4.4 | 5.1 | 42 |
| 3, 21 | 9,241 | 81 | 2,310 | 36 | 37 | 290 |
| 257, 21 | 18,482 | 74 | 4,530 | 71 | 62 | 590 |

1. Against one thread, copied rows can gain at most 7 to 63 times in this table, and rows that stay on the GPU more.
2. Against 64 threads, dense rows that are copied to the host gain nothing. PCIe alone takes as long or longer. At $q = 3$ and $d = 21$ only 198 of 9,241 values are not zero, so sparse rows of 4 bytes for each would take 25 ns there.
3. Without the copy, memory traffic of the atomics is the limit, not arithmetic.

For records the counts are of the kernels above, and the bytes are those of the columns, the rows and the atomics. The CPU was measured on the same processor with one thread. In the last column the larger one of the times for integers and memory counts for the rows.

| $q$, $d$, rounds | Bytes of a row | Launches for the relations | CPU, 1 thread, measured | CPU, 64 threads, divided | GPU, rows stay there, estimate | PCIe for the copy, estimate |
|---|---:|---:|---:|---:|---:|---:|
| 2, 3, 3 | 10 | 3 | 11 | 0.17 | 0.08 | 0.3 |
| 2, 11, 11 | 376 | 11 | 460 | 7.2 | 4.2 | 12 |
| 2, 21, 21 | 2,476 | 21 | 5,600 | 87 | 53 | 79 |
| 2, 5, 1000 | 6,010 | 1,000 | 13,400 | 210 | 66 | 190 |
| 3, 3, 3 | 74 | 3 | 84 | 1.3 | 0.4 | 2.3 |
| 3, 11, 11 | 3,002 | 11 | 2,900 | 45 | 18 | 95 |
| 3, 21, 21 | 19,802 | 21 | 16,700 | 260 | 140 | 630 |
| 257, 21, 21 | 39,604 | 21 | 25,900 | 400 | 250 | 1,260 |

Times are nanoseconds for a shot again. So records look like detectors. Rows that stay on the GPU can gain at most 2 to 4 times against 64 perfect threads, and copied rows gain nothing there. The atomics of the noise are most of the traffic at $q = 2$. A launch has a fixed cost that the estimate leaves out. With 1,000 levels it can be the largest part, so the benchmark times that case.

A dense circuit with 300 qudits, 30 layers and 3 rounds gains less. One event of its noise reaches about a third of the records. The estimate is 240 ns for a shot at $q = 2$ and 440 ns at $q = 3$, against 220 ns and 1,340 ns measured with 4 threads of the CPU.

There are three ways to have less of that traffic. We build none of them before a real A100 has shown that it matters.

- **Small pieces.** If a piece fits the 40 MB of L2 cache, the atomics stay in the cache. This needs no new kernel. At $q = 2$ and $d = 21$ such a piece has fewer than 20,000 work items, so the GPU is not full. The benchmark varies the size of a piece to find the best one.
- **Tiles in shared memory.** A group of threads draws one tile in its shared memory and writes it out once. A tile has 4 KB at $q = 2$ and $d = 3$, but 170 KB at $d = 11$ and up to 512 KB later. In stripes of 32 KB, each group would draw all candidates of the tile and keep those of its stripe, so 170 KB cost six times the draws.
- **Candidates sorted by shot.** One launch writes the candidates, a second one sorts them by shot, and in a third one a work item owns a shot and needs no atomics. A candidate then takes about 16 bytes written, sorted and read, against 128 bytes for each atomic. At $d = 21$ a candidate has about two atomics. This is the way to try if small pieces are not enough.

So a GPU pays on a machine with few cores, or when the next step runs on the GPU as well, such as decoding, counting or post-selection. The CPU stays faster for single shots and for calls below some number of tiles, since a launch and a copy have a fixed cost. `benchmarks/gpu/perlmutter.sh` measures that number, and all kinds of results, on one node of Perlmutter.

## Proposal for the public interface

The samplers get `device="cpu"` or `device="gpu"`, with `"cpu"` as the default. sdim never chooses by the size of a call. `"gpu:1"` is the second GPU. The rows, seeds and errors for wrong arguments are those of the CPU. `sdim.gpu_available()` says whether there is one. With `device="gpu"` and without a GPU the call raises an error. It needs the event streams, so it can only become public together with `sdim._streams.EVENTS`.

## Adding a kernel

1. Write `native/src/gpu/<module>.cpp` in the C++ of `device.hpp`. A module has one structure of arguments with fields of 8 bytes, and `items` comes first. A kernel is a function `name_item(args, item)` and a line `SDIM_KERNEL(name, Args)`. Work items share memory only through the atomic functions of `device.hpp`, and there are no barriers and no shared memory. So a loop on the CPU is a correct run.
2. Add the module to `MODULES` in `build.py` and run it.
3. Write the arguments as a `ctypes.Structure` in a Python module of its own. `gpu.kernel(module, name)` finds the kernel and `_gpu.launch` starts it. `_gpu.Memory` holds what has to be given back.
4. Test it with the stand-in driver from both sources. If `ptx_to_c.py` does not know an instruction it raises an error, and the instruction needs a line there.

Metal and HIP need another `device.hpp` and another `_gpu.py`, with the same kernels.

## Sources

- NVIDIA, [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) 9.5: PTX versions and drivers, `mul.hi.u64`, and `atom`, which is relaxed without a qualifier.
- NVIDIA, [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/index.html) 13.5 and [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
- NVIDIA, [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html): the cache of compiled kernels.
- NVIDIA, [A100 architecture whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf): integer rate, L2 cache and PCIe.
- NERSC, [Perlmutter architecture](https://docs.nersc.gov/systems/perlmutter/architecture/): memory bandwidth of the GPU nodes.
