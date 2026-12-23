# sdim, Stim and ultsim on the tables of the ultsim paper

The circuits of the benchmark tables of arXiv 2612.28715, timed for sdim (held to AVX2 as well),
Stim and ultsim. Every cell is checked against Stim before it is timed.

## ultsim

- Source: https://github.com/aly-nasrallah/ultsim at `bd94cf3bca7cc99a901e1ce87ffa7eef307deae3`, MIT.
  Built outside the checkout. Its code is not part of sdim.
- Build: its first import runs `cc -O3 -std=c99 -shared -fPIC -pthread -march=native` on
  `ultsim_ext.c` and `ultsim_kernels.c`, with no network access.
- Compiler: gcc 13.3.0 (Ubuntu). `-march=native` is rocketlake here.
- Instructions: 256-bit vectors with AVX-512 VL and `vpopcntq`; no 512-bit registers.
- Threads: its own pthread pool, all 4 CPUs unless `ULTSIM_THREADS` says otherwise.
- Tests: `python tests/test_ultsim.py`, 70 pass. Three of them are Qiskit tests that return at once,
  since Qiskit was not installed.

Stim is the 1.16.0 wheel, which loads its SSE2 module (`stim._stim_sse2`). The paper compiles Stim
with `-march=native` on its servers, so Stim is slower here than it could be. sdim picks AVX-512.

## Running

One environment each: sdim (`pip install -e` of the commit to time, and `stim` for the check),
Stim (`stim==1.16.0 numpy`) and ultsim (`numpy stim==1.16.0`).

```bash
ARGS="--python sdim=.../bin/python --python stim=.../bin/python --python ultsim=.../bin/python \
      --ultsim /path/to/ultsim --work /path/to/scratch"
python run.py $ARGS --check --out checks.jsonl                          # in sdim's environment
python run.py $ARGS --checks checks.jsonl --out times.jsonl --threads 1,4
python report.py times.jsonl > tables.md
```

## Columns for later branches

`sdim` and `sdim-avx2` are `750c0bfead752161ee872453d38aab1239e8a3a5`. Two later branches have
columns of their own, built the same way, at one thread and with AVX-512.

- `sdim-symbols` is `b75ff93f` (`pauli-strings-through-circuits`). Shots and one shot come from
  `SymbolRun(circuit, resets=False).sample`. Strings and generators go through the circuit with
  `PauliString.after` on a `PauliRun`.
- `sdim-batched` is `batched-tableau-measurements` through the same calls as `sdim`. Cells of size
  up to 1,000 (`cells.py` sizes) are `37d6d10a`, larger ones `9ff3e926`.

Name their interpreters with `--python sdim-symbols=...` and `--python sdim-batched=...`. These
columns were timed in a later pass than the others, on the same machine with nothing else running.

`on_commit.sh COMMIT FOLDER` times only the Pauli string cells, the generator cells and one shot of
`measure-3000` and `scrambled-3000` on a given commit.

## Results

`results/tables.md` has every table, the won, tied and lost cells of each column and the ten worst
cells. `results/shots.jsonl` has one line per process for the shot cells, times in seconds.

## Pauli rows

`results/pauli-rows-035f696c.md`, `-cf552896.md` and `-67752344.md` time the private entries of
`sdim/_pauli_direct.py` on `faster-pauli-rows`, against ultsim and Stim by turns, at one thread.
Both tools take and return the same data, and everything built from the circuit is inside "new".

- A string goes in and out as one byte a qubit, x + 2 z, which are also ultsim's codes. ultsim's
  call is `conjugate`. sdim's is `string_through` when new, and a kept `PauliRun` when prepared
  (at `67752344` prepared is `string_through` again).
- Generators are n rows of bits with their phases. ultsim builds `PauliRows`, sets Z_0 .. Z_{n-1}
  and calls `apply`, and keeps its bits by qubit. sdim calls `generators(PauliRun(circuit))` and
  keeps its bits by row. Neither is transposed.
  `035f696c` also times one shot of `measure`, `scrambled`, `rep` and `surface` as `sdim-symbols`.
- ultsim returns the signs of the letters I, X, Y and Z. sdim counts phases on X^x Z^z.
  `sdim-direct-signs` adds the turn to letter signs inside the call and is the equal version.
  `sdim-direct` is the entry as it is.

These ultsim times are not those of `results/tables.md`, where ultsim was given a string as text and
its generator rows were built before the clock started.

## One shot

`results/one-shot-732f5029.md` and `-f08c30bf.md` time `sdim._symbol_run.one_shot(circuit, seed, resets=False)` of
`732f5029` and `f08c30bf` on `faster-pauli-rows` against ultsim's one shot, by turns, at one thread.

`f08c30bf` can give wrong records at odd q. The branch from `ecb73413` on has the fix. The cells
here are at q = 2, where neither the records nor the timed code changed, so `ecb73413` was not
timed again.

## What a time is

- "new" is the first call of a new process on inputs made just before it. "prepared" is a later
  call that reuses what the tool keeps: Stim's compiled sampler, sdim's Program, ultsim's symbolic
  result. A tool that keeps nothing does the work again. Reading circuits is never timed. For shots,
  three calls go untimed between "new" and "prepared", since sdim reuses its reference shot only
  from a later call on.
- Five processes per tool in each of two orders. A tool over 30 s a call gets one process per
  order, and one over 10 s no prepared call.
- One thread and four threads are separate runs, pinned to as many CPUs.
- sdim's one shot is `sample_measurements(1, method="tableau")`, its shots `sample_measurements`.
  ultsim's one shot is `simulate(symbolic=False)`, its shots `simulate` then `sample`. Its records
  include one outcome per reset, which Stim's do not.

## The agreement check

A noiseless record is uniform on an affine space over GF(2). `check.py` learns that space from
Stim samples and requires every record of a tool to lie in it, the shots to span all of it, and
64 random parities to be unbiased. Generators must stabilize Stim's final state and be
independent. A Pauli string must equal Stim's.

Stim draws from a generator with 19,937 bits of linear state, so the shots of one circuit span at
most that many dimensions. For `stimrandom-1000` (51,000 records) the space is gathered from
variants of the circuit that read the random stream elsewhere.

## Size limits

`cells.py` holds them (`LIMITS`). The machine has 4 CPUs and 15 GiB. sdim runs out of memory on
20,000 qubits, so those cells have Stim and ultsim only.

## What connects this to the grid

Nothing in the grid's own files changed. To list these tables from the grid's README, add:

```
The circuits of the ultsim paper, with sdim, Stim and ultsim: [ultsim/](ultsim/README.md).
```
