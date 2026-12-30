# Copilot status

- UTC: 2026-12-30T22:56:09Z
- Task: SDIM-COPILOT-001
- Note: I take loss 4
- Read: SDIM-PLAN-061, SDIM-PLAN-062
- Branch: `less-memory-at-start`
- Model for status and timings: Sonnet 5.6, high effort
- Prior session: GPT-6.3 Astra, effort not reported
- Baseline measured at: original base `7cc2786520121e1f93e1bfab7aa5b87921217a70`
- Current base: `1a78b67788318ee51fe7057b1edd213394a3a9e4`, in merge `e3bf08efa56b2067a8f5abed7cece42514740bf3`. Native files changed: **MUST rebuild**
- Review: none yet
- Earlier local edits: set aside entirely
- Optimization: none yet. No win claimed
- Exact next step: rebuild native on `1a78b677` and repeat the timing before the `program.py` split
- Code and review: Opus 5.6 is required but not available. Sonnet 5.6 is for timings only

## Checks on the original base

- `SDIM_NO_NATIVE=1 pytest -n 2 --dist loadfile` on `test_lazy_imports`, `test_jit_modes`, `test_locks`,
  `test_signals`, `test_circuit_bulk` (mandatory): **timed out after 270 s**. 583 passed, 25 skipped,
  0 failures seen, 15 unfinished.
- Ruff passed.

## Paired startup baseline

All values are medians of 5 fresh processes, as `sdim-first order / Stim-first order`.
"After" is not measured: nothing has been optimized.

### Peak memory (VmHWM, MiB)

| pyc | cell | sdim before | sdim after | Stim |
|---|---|---|---|---|
| cached | d3 shot | 44.4 / 44.3 | not measured | 38.0 / 38.0 |
| cached | d3 noiseless | 43.7 / 43.8 | not measured | 37.9 / 37.9 |
| cached | d3 DEM | 45.8 / 45.7 | not measured | 38.0 / 38.0 |
| cached | d11 shot | 45.8 / 45.8 | not measured | 39.7 / 39.7 |
| cached | d11 noiseless | 45.7 / 45.6 | not measured | 39.6 / 39.7 |
| cached | d11 DEM | 56.0 / 56.0 | not measured | 46.0 / 46.1 |
| uncached | d3 shot | 63.4 / 63.4 | not measured | 38.0 / 38.0 |
| uncached | d3 noiseless | 62.9 / 63.0 | not measured | 37.9 / 38.0 |
| uncached | d3 DEM | 74.2 / 74.2 | not measured | 38.0 / 38.0 |
| uncached | d11 shot | 63.3 / 63.4 | not measured | 39.7 / 39.7 |
| uncached | d11 noiseless | 63.2 / 63.2 | not measured | 39.7 / 39.7 |
| uncached | d11 DEM | 74.2 / 74.2 | not measured | 46.1 / 46.0 |

### First call and package import (ms)

| pyc | cell | sdim call | Stim call | sdim import | Stim import |
|---|---|---|---|---|---|
| cached | d3 shot | 1.43 / 1.36 | 1.45 / 1.44 | 48.9 / 39.9 | 5.72 / 5.57 |
| cached | d3 noiseless | 0.163 / 0.152 | 0.036 / 0.035 | 39.8 / 39.6 | 5.60 / 5.65 |
| cached | d3 DEM | 0.383 / 0.336 | 0.554 / 0.550 | 61.2 / 52.3 | 5.60 / 5.47 |
| cached | d11 shot | 1.64 / 1.54 | 1.59 / 1.60 | 41.3 / 39.9 | 5.58 / 5.53 |
| cached | d11 noiseless | 0.472 / 0.447 | 0.481 / 0.428 | 43.4 / 40.1 | 6.14 / 5.51 |
| cached | d11 DEM | 7.84 / 8.03 | 63.7 / 63.2 | 51.8 / 51.9 | 5.61 / 5.45 |
| uncached | d3 shot | 8.82 / 8.60 | 1.59 / 1.52 | 230 / 220 | 5.63 / 5.65 |
| uncached | d3 noiseless | 0.172 / 0.178 | 0.037 / 0.039 | 220 / 222 | 5.57 / 6.14 |
| uncached | d3 DEM | 0.341 / 0.327 | 0.554 / 0.555 | 304 / 319 | 5.55 / 5.72 |
| uncached | d11 shot | 8.47 / 8.67 | 1.83 / 1.97 | 213 / 224 | 5.53 / 5.68 |
| uncached | d11 noiseless | 0.425 / 0.428 | 0.429 / 0.433 | 213 / 218 | 5.59 / 5.78 |
| uncached | d11 DEM | 4.31 / 4.30 | 64.8 / 63.5 | 311 / 313 | 5.93 / 5.77 |

RSS added by the import, both orders: sdim cached 10.5 MiB (shot, noiseless) and 12.7 MiB (DEM);
sdim uncached 30.8 and 39.6 MiB; Stim 4.7 MiB in all cells.

### Method

- Native backend (AVX-512). The extension was built from the branch checkout; `native/` there matched
  the original base. Python 3.12.3, Stim 1.16.0 wheel, Linux, AMD EPYC 9V74 with 2 vCPUs.
- Each sample is a fresh process pinned to one CPU, one BLAS/OpenMP/numba thread. numba was never loaded.
- Circuits: grid `rot-d3` and `rot-d11` (rounds = d, depolarizing p = 0.001), seed 12345. sdim uses the
  grid's `to_sdim`, Stim its Stim text.
- NumPy and `numpy.random` are imported before any clock. Import covers the package and the public names
  used. The call is the first packed `sample_detectors(1)`, one noiseless tableau shot, or the DEM.
  Circuit construction is outside the call time. Peak memory is read right after the call.
- Cells run in blocks of 5 per order after one discarded warm-up. "Uncached" is `-B` with no sdim
  `__pycache__`; "cached" has it filled. NumPy, the standard library, Stim and helpers are cached in both.

### Caveats

- 5 samples per order, no confidence intervals. Peak memory spread is about 0.2 MiB. Orders mostly agree
  within 10%. Import times have outliers (up to 101 ms cached, 314 ms uncached), as does the uncached
  Stim d11 shot (up to 7.8 ms).
- Shared 2-vCPU VM. An attempt that overlapped a test run was discarded. The final run waited for it and
  rejected any sample with a test or build process seen before or after it (none). Other load is not checked.
- The d11 DEM is faster uncached while its call adds less RSS (0.4 against 9.2 MiB). Inferred, not
  profiled: memory freed after compiling source is reused.
- The uncached shot call is slower, presumably because modules compile lazily inside it.
- Outputs are not like for like: sdim noiseless rows include RESET columns (49 and 2641 against 33 and
  1441); DEM sizes are 128 and 7592 sdim mechanisms against 221 and 24485 Stim errors. Random bits differ
  between the tools at the same seed.
