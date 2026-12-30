# Sampling on a GPU

Part of the [sdim documentation](../../README.md).

This page plans the GPU code of the event samplers. The draws are those of [noise-events.md](noise-events.md), [frame-events.md](frame-events.md) and [measurement-records.md](measurement-records.md), so a seed gives the same bytes on a GPU and on the CPU. The code is private and nothing in sdim calls it yet. The GPU times for sampling are estimates. The section on decoding also gives measurements on an A100.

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

**Dense circuits.** If the relations have too many terms, the CPU draws the records as frames with fills. Record $c$ is then $m_c = r_c + D_c + \sum_f a_{cf} u_f$ with the reference $r_c$, the noise $D_c$ and fills $u_f$. This is a relation of level 0 that reads fills, so the fills get columns of their own and the kernels above do the rest. One more kernel writes these fills in the order in which the frame sampler draws them. The first shot of a seed is another one, as in [measurement-records.md](measurement-records.md). The CPU works out its difference, and the GPU adds it to the row. This needs a version of sdim whose CPU sampler has these fills, and `dense_plan` raises an error in others. It also needs the table of the frame sampler, which has a limit for its size. A circuit with 400 qudits, 40 layers of gates and 4 rounds of measurements is over it.

Composite $q$ and records without the columns of RESET stay on the CPU.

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

The tests need no GPU. A test without clang compares the hash of the C++ sources with the one in the first line of each PTX file. `tests/gpu/driver.cpp` is a stand-in for the driver that runs the kernels in loops, in order or shuffled, on one or several threads. The kernels come from two places: the C++ source, and the PTX file itself, which `tests/gpu/ptx_to_c.py` turns into C. Both give the stored rows of `event_vectors.json` and those of the CPU on random models at 13 values of $q$ from 2 to 2147483629. For the sampling estimates below, the same checks and timings on real hardware are still needed.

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

## Decoding resident rows

The binary trials below compare union-find with the same decoder on the CPU. For qubits the default CPU
decoder is matching. Its running time can be shorter, and its prediction can differ. These measurements
do not include sampling or the initial upload.

The first trial uses unweighted union-find at $q = 2$ with one observable, at most 16,384 detectors and at most two
per edge. Upload the CPU decoder's graph once, after it has chosen its generators. For $D$ detectors keep $D+1$
offsets of 4 bytes each. Each incidence takes 2 bytes for the neighbor plus one (zero at a boundary) and the
observable bit. Read little-endian detector bits directly from the packed rows. Ignore observables and padding.

One work item owns a shot. A vertex keeps how many half steps its odd, unanchored cluster has grown, capped at two.
Advance all such vertices before joining edges. Two half steps between the endpoints suffice to join two clusters,
since their endpoints were in separate clusters at each step. A boundary needs two steps at its one endpoint. Keep a
binary potential at each vertex whose difference across every joined edge equals the observable bit, with zero
potential at the boundary. Then every solution predicts the XOR of the fired potentials, including ties. An unsolved
odd cluster contributes zero. A redundant check inside a cluster can flag a conflict early. On conflict or overflow,
copy that shot to the unchanged CPU decoder. Never guess a prediction.

| Noise | Distance | Graph bytes | Row bytes | Vertex limit $M$ | Work bytes/shot | Shots in 256 MiB | CPU ns/shot, 64 cores | Find fired / grow / correct, one core, ns | Rows to retry |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 5 | 2,284 | 16 | 64 | 517 | 502,784 | 13.1 | 84 / 214 / 168 | 441 |
| 0.001 | 11 | 31,036 | 166 | 256 | 2,053 | 120,832 | 138.9 | 989 / 2,765 / 1,549 | 0 |
| 0.001 | 21 | 236,076 | 1,156 | 512 | 4,101 | 50,944 | 1,040.8 | 6,929 / 24,576 / 10,386 | 0 |
| 0.005 | 11 | 31,036 | 166 | 1,024 | 8,197 | 31,744 | 1,090.5 | 2,321 / 19,908 / 31,784 | 4,668 |
| 0.005 | 21 | 236,076 | 1,156 | 4,096 | 32,773 | 7,680 | 9,586.1 | 15,922 / 186,966 / 253,516 | 180 |

Work space is $M+1$ four-byte entries, $2M$ two-byte lookup slots and one byte for the prediction or flag. Capacity
counts input and work space for one piece of whole sampler tiles, excluding the graph and retry buffers. The CPU times
use the rotated surface codes of the grid at 7cc27865 with as many rounds as the distance and sampler seed 12346.
We ran 1,048,576, 203,360 and 29,051 shots at distances 5, 11 and 21 respectively. The 64-core column is the median
for pinned workers on one EPYC 7763 socket with dense byte rows. On one core we timed the scan for fired detectors
separately from the mean growth and correction times. Those two probes each include about 29 ns of clock overhead
and omit insertion of fired vertices.

The last column counts shots with a conflict or more than $M$ vertices in CPU traces. At noise 0.005 and distance 11,
limits of 256 and 512 would send back 83,297 and 4,990 shots. At distance 21 the smallest shot needed 1,044 vertices,
the largest 3,695. Even a limit of 2,048 would send back 3,820 shots. A limit of 4,096 needs 13 bits for a parent
including the boundary. The root's answer and a child's potential can share one bit because only a child has a link.

In a first trial at noise 0.001 the packed input was already on an A100 with 40 GB. We timed nine calls after a
warm-up. The median includes launches, copies of predictions, copies of flagged rows and their CPU decoding.
Sampling, input upload, decoder construction and workspace allocation were outside the timer. For a second CPU
comparison we also supplied the lists of fired detectors in advance. The predictions agreed on all 1,280,987 shots.

| Distance | A100 ns/shot | CPU ns/shot, 64 cores, lists ready | Speedup over lists | Rows retried |
|---:|---:|---:|---:|---:|
| 5 | 9.02 | 11.89 | 1.32× | 441 |
| 11 | 49.82 | 111.95 | 2.25× | 0 |
| 21 | 640.78 | 879.33 | 1.37× | 0 |

A second trial indexes the initially fired detectors by their order in the packed row. A hash table holds only
vertices added during growth. We collected flagged rows across pieces and retried them in one batch on up to
16 physical CPU cores, one compiled decoder per worker. The table also gives the same GPU with serial retries.
All times are median ns per shot for nine interleaved calls after warm-up, on the 40 GB A100. The piece budget
was 256 MiB at noise 0.001 and 1 GiB at 0.005. Both paths include output copies and every retry. All predictions
agreed with the CPU. The reference has the lists of fired detectors ready.

| Noise | Distance | CPU, 64 cores | A100, serial retries | A100, parallel retries | Speedup with parallel retries |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 5 | 11.89 | 8.55 | 4.23 | 2.81× |
| 0.001 | 11 | 111.95 | 27.38 | 27.26 | 4.11× |
| 0.001 | 21 | 879.33 | 282.06 | 282.29 | 3.11× |
| 0.005 | 11 | 1,024.42 | 2,337.57 | 396.25 | 2.59× |
| 0.005 | 21 | 9,122.42 | 8,546.26 | 4,659.66 | 1.96× |

At distance 21 and noise 0.001 there were no retries. Creating the workers' decoders anyway raised a single
batch from 18 to 106 ms with construction and cleanup included. Those timings start after driver initialization
and input upload. A caller with only one batch has little reason to prepare a pool in advance.

A third trial drops disconnected components with no edge carrying the observable. A boundary ends growth and
does not join two components. A mask keeps 72 of 120 detectors at distance 5, 720 of 1,320 at 11 and 4,840 of
9,240 at 21. Only the GPU input to growth changes. A CPU retry still gets the original row, including every
omitted detector. The workers share read-only growth tables and start only on the first retry.

| Noise | Distance | $M$ | A100 ns/shot with CPU retries | Speedup over 64 cores with lists ready | Rows retried |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 5 | 64 | 3.82 | 3.11× | 435 |
| 0.001 | 11 | 256 | 17.76 | 6.30× | 0 |
| 0.001 | 21 | 512 | 136.49 | 6.44× | 0 |
| 0.005 | 11 | 512 | 264.51 | 3.87× | 4,668 |
| 0.005 | 11 | 1,024 | 287.21 | 3.57× | 4,668 |
| 0.005 | 21 | 2,048 | 2,442.53 | 3.73× | 181 |
| 0.005 | 21 | 4,096 | 2,336.30 | 3.90× | 180 |

The same nine-call protocol includes masking and a single batch of retries on up to 16 cores. All predictions
agreed. At distance 21 and noise 0.001 a single batch including construction and cleanup took 18.6 ms. We also
tried computing exact corrections on the GPU for the 180 conflicts at distance 21 and noise 0.005. That kernel
and the result copy alone took 214 ms, compared with about 15 ms for the CPU retry step.

### Odd prime dimensions

The private trial in `sdim/_gpu_decode.py` also takes odd primes $q < 2^{31}$. It predicts one observable
for unweighted union-find. Each edge touches one or two distinct detectors, with a nonzero coefficient
at each. Read the residues of the detectors as little-endian values of one, two or four bytes. Pack
one bit per detector for finding the fired ones. Keep the original values for growth and retries.

Work modulo $q$. Give detector $u$ a potential $p_u = y_u(X+z_u)$. Start with $y=1$ and $z=0$ at one
detector per component. Follow a spanning tree. For an edge with coefficients $a,b$ at $u,v$ and
observable label $\ell$, choose $y_v,z_v$ to satisfy

$$
a y_u = -b y_v, \qquad z_u-z_v = \ell/(a y_u).
$$

Check both equations on all internal edges and mark those that fail. A boundary edge at $u$ fixes
$X=\ell/(a y_u)-z_u$. Two boundaries must agree once growth brings them into the same cluster.

For a syndrome $s$ keep the charge $C=\sum_u y_u s_u$ and the sum $P=\sum_u y_u z_u s_u$ of each cluster.
Add both on a merge. Grow a cluster while it has no boundary and $C\ne 0$. On $m$ vertices a
spanning tree gives $m-1$ independent columns by leaf elimination. Each unmarked internal column
has zero dot product with $y$, so $C=0$ is necessary and sufficient for a solution. A boundary adds
a column with nonzero dot product and makes every syndrome solvable.

Let $H$ contain the detector columns of the grown edges and $L$ their observable labels. Use the
boundary value of $X$, or zero without a boundary. The equations give $H^T p=L$. Even if several corrections
tie for least weight, every $x$ with $Hx=s$ gives the same prediction

$$
L^T x = p^T Hx = p^T s = P + XC.
$$

Sum over the final solved clusters. An unsolved cluster contributes zero, as on the CPU.

The limit $M$ counts fired and newly reached vertices per shot. It is a power of two from 1 to 4,096.
If $q\le 4{,}095$, every $z_u$ is zero and each boundary fixes $X$ to zero or one, store $8{,}191-C$
in the parent field of a root. This exceeds every vertex index. Otherwise keep the charge, $P$ and
the boundary value in three separate 32-bit words per vertex.

The graph takes up to 16,384 detectors. For $E$ edges require $M(E+1)\le 2^{28}$ to respect the CPU
matrix limit. On reaching a marked edge or conflicting boundaries, even at zero charge, flag the
shot with $q$. The same flag covers an unreduced fired value. Exceeding $M$ gives $q+1$. For either
flag discard the partial result and decode the original detector row on the CPU, including any
detectors omitted by the mask. Put the prediction back at the shot's original position.

### Counting wrong predictions while sampling

The private call `_count_errors(stream, shots)` takes the next shots of a GPU event stream for the
same model. It returns a pair of integers, the number of wrong predictions and the number of shots.
It requires the same device, detector layout and dimension, and exactly one observable. Use the
same model when constructing both objects. Two different graphs can have the same layout.

The sampler keeps each tile on the GPU until the decoder has finished reading it. For an ordinary
row the last kernel compares the prediction with the observable in the original row. The kernel
reuses the space for the finished forest to hold one zeroed 64-bit word per group of 32 rows.
A wrong prediction adds one to the low half. A row to be retried adds only its own bit in the
high half. Each bit has a single writer and the count is at most 32, so the two halves cannot
carry into each other. Unused bits in a final short group stay zero.

Copy these words to the host, then gather only the rows named by their high halves. The host
decodes each such row in full and compares the result with its saved observable exactly once.
A retry batch holds at most 8 MiB of unpacked detector values. A call that needs no retries
transfers eight result bytes per 32 shots, rounded up separately for each decoder batch.
The producer allocates pinned space for copying its rows only when a caller requests that copy.
If the decoder fails, the stream keeps its previous shot position.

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
