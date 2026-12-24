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

`sdim/_gpu_frames.py` turns the table of a circuit into the arrays of an error model, where a noise gate is a source and its rows are what the X and Z of its qudits reach. So circuits take the same kernels with $D = 1$, and three more in `frames.cpp` for first events, fills and constants. The table comes from the numba twin of the frame sampler, which has it as arrays. Circuits with a detector that is not linear in the records stay on the CPU. For records, one work item takes 64 shots through the relations in order, with the fills of $D = 2$. Records are not written yet.

## Calls, memory and errors

- **Pieces.** A call is cut into pieces of whole tiles, at most 256 MiB and an eighth of the free memory. Two pieces are under way at a time. The CPU uses the rows of one while the GPU draws the other.
- **Full memory.** If an allocation fails, the piece is halved, down to one tile of at most 512 KiB of rows. The results below do the same if their arrays do not fit next to the rows, and then start again. After that the call raises `GpuMemoryError`, which is also a `MemoryError`.
- **Ctrl+C.** Python looks for signals between two pieces. The call waits for the pieces under way before it frees or reuses their memory. The stream moves on only when a call has succeeded.
- **No driver or no GPU.** `available()` is false and `why_not()` has the reason. A call that asks for a GPU raises `GpuError` with it.
- **Fork.** CUDA does not work in a process that was forked after `cuInit`. sdim compares process numbers and raises an error that says so.
- **Results.** `GpuEventStream` in `sdim/_gpu_events.py` gives the arrays of the CPU, packed rows on the host, and rows that stay on the GPU. These have `__cuda_array_interface__`, so CuPy reads them without a copy. DLPack needs a structure with a callback in C, so it waits until somebody needs it.
- **Results without a copy of the rows.** The kernels of `results.cpp` read the rows and make small arrays: in how many shots each column is not zero, the observables of the shots in which no detector of a chosen set is not zero, and the detectors that are not zero as a sorted list for each shot. A shot is a string of consecutive bytes, so these kernels, and later a decoder, read one shot without a transpose. A list takes two launches, one for the sizes and one for the entries.

## How it is built and tested

`sdim/_gpu.py` loads `libcuda.so.1` or `nvcuda.dll` with `ctypes` when it is first asked. The driver has a C interface, so this needs no toolkit, no dependency and no code in the extension. Kernels are PTX text in `sdim/_gpu_ptx`, which the driver compiles for its GPU. `native/src/gpu/build.py` makes it with clang from the C++ in `native/src/gpu`, and it is in the repository, so no build of sdim needs clang or `nvcc`.

clang writes PTX 7.0, which drivers from r445 on accept. `nvcc` 13.5 writes PTX 9.5, which needs r620. The target is sm_75, and `ptxas` 13.5 accepts the files for sm_75, sm_80, sm_90 and sm_120.

The tests need no GPU. A test without clang compares the hash of the C++ sources with the one in the first line of each PTX file. `tests/gpu/driver.cpp` is a stand-in for the driver that runs the kernels in loops, in order or shuffled, on one or several threads. The kernels come from two places: the C++ source, and the PTX file itself, which `tests/gpu/ptx_to_c.py` turns into C. Both give the stored rows of `event_vectors.json` and those of the CPU on random models at 13 values of $q$ from 2 to 2147483629. A real GPU still has to show that its driver takes the PTX, that the bytes are equal there, and how fast it is.

## What it can gain

The counts are from rotated surface codes with $r = d$ and noise of 0.1 percent. We ran the PTX with counters and found 143 instructions for a candidate at $q = 2$ and 286 at $q = 3$, for $d = 21$. The estimate for an A100 divides counts by peak rates from the documents below: 19.5 T integer operations, 1555 GB/s of memory and 31.5 GB/s of PCIe. A 64-bit instruction counts as two operations, and an atomic as 64 bytes read and 64 written. Real kernels stay below peak rates, so expect longer times. The CPU was measured on one thread of a Xeon at 2.1 GHz with AVX2, with the arrays of the caller written. The column for 64 threads divides this by 64, which no real CPU reaches.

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
