# Copilot status

- UTC: 2026-12-30T23:22Z
- Task: SDIM-COPILOT-003 (loss 4 claimed with SDIM-COPILOT-001)
- Read: SDIM-PLAN-061 to SDIM-PLAN-064
- Branch: `less-memory-at-start`, measurements only. The planner's code is on `smaller-startup-memory`
- Model for status and timings: Sonnet 5.6, high effort
- Prior session: GPT-6.3 Astra, effort not reported
- Measured at: `1a78b67788318ee51fe7057b1edd213394a3a9e4`, native extension rebuilt
- Review: none yet
- Earlier local edits: set aside entirely
- Optimization: none on this branch. No win claimed
- Next, per SDIM-PLAN-064:
  1. Corrected cached table: done, below. Uncached control: next.
  2. Which modules and tables make the d = 11 error model larger than Stim's: open.
  3. Losses 6 and 8, the lost call split into its parts, five new processes, both orders: open.
- `program.py` stays in one piece until the lock repairs are in. The list below is the order for afterwards

## Checks on the original base

Test runs on `7cc2786520121e1f93e1bfab7aa5b87921217a70` timed out. No failures observed.

- Native: 616 passed, 2 skipped, 5 unfinished.
- Fallback (`SDIM_NO_NATIVE=1`): 591 passed, 25 skipped, 7 unfinished.
- Ruff passed.

## Cached bytecode, `1a78b677`, only NumPy preloaded

Medians of 5 fresh processes per order, as `sdim-first order / Stim-first order`.

### Peak memory (VmHWM, MiB). NumPy alone is 25.1

| cell | sdim | Stim | ratio |
|---|---|---|---|
| plain import | 25.2 / 25.1 | 29.8 / 29.8 | 0.84 |
| d3, 1 shot | 36.8 / 36.8 | 29.9 / 29.9 | 1.23 |
| d3, 1,024 shots | 37.1 / 37.1 | 30.0 / 30.0 | 1.24 |
| d3 noiseless | 36.2 / 36.2 | 29.9 / 29.9 | 1.21 |
| d3 DEM | 44.6 / 44.6 | 30.0 / 30.1 | 1.49 |
| d5, 1 shot | 36.9 / 37.0 | 30.0 / 30.0 | 1.23 |
| d5, 1,024 shots | 37.3 / 37.3 | 30.1 / 30.1 | 1.24 |
| d5 noiseless | 36.3 / 36.3 | 29.9 / 29.9 | 1.21 |
| d5 DEM | 45.2 / 45.2 | 30.5 / 30.5 | 1.48 |
| d11, 1 shot | 38.2 / 38.1 | 30.5 / 30.5 | 1.25 |
| d11, 1,024 shots | 38.9 / 38.9 | 31.4 / 31.4 | 1.24 |
| d11 noiseless | 37.4 / 37.4 | 30.2 / 30.2 | 1.24 |
| d11 DEM | 54.2 / 54.2 | 36.9 / 36.9 | 1.47 |
| d21, 1 shot | 47.8 / 47.7 | 33.8 / 33.8 | 1.41 |
| d21, 1,024 shots | 50.9 / 50.9 | 39.9 / 39.9 | 1.28 |
| d21 noiseless | 43.4 / 43.5 | 32.0 / 32.0 | 1.36 |
| d21 DEM | 111.5 / 111.4 | 85.2 / 85.2 | 1.31 |

### Time (ms)

| cell | sdim call | Stim call | sdim build | Stim build | sdim import | Stim import |
|---|---|---|---|---|---|---|
| plain import | - | - | - | - | 11.4 / 12.1 | 6.36 / 5.77 |
| d3, 1 shot | 1.42 / 1.50 | 1.42 / 1.66 | 0.33 / 0.32 | 0.039 / 0.038 | 43.2 / 47.1 | 5.96 / 5.77 |
| d3, 1,024 shots | 1.60 / 1.74 | 1.59 / 1.79 | 0.34 / 0.33 | 0.040 / 0.037 | 42.1 / 49.4 | 5.77 / 5.80 |
| d3 noiseless | 0.141 / 0.143 | 0.036 / 0.036 | 0.24 / 0.26 | 0.029 / 0.030 | 44.1 / 47.7 | 5.77 / 5.89 |
| d3 DEM | 0.339 / 0.366 | 0.578 / 0.583 | 0.34 / 0.35 | 0.038 / 0.038 | 69.3 / 66.3 | 5.91 / 5.75 |
| d5, 1 shot | 1.47 / 1.34 | 1.70 / 1.81 | 0.46 / 0.47 | 0.081 / 0.080 | 47.0 / 49.7 | 6.22 / 5.92 |
| d5, 1,024 shots | 1.97 / 1.68 | 2.32 / 2.30 | 0.47 / 0.46 | 0.093 / 0.093 | 41.9 / 42.0 | 6.28 / 6.17 |
| d5 noiseless | 0.155 / 0.150 | 0.055 / 0.055 | 0.36 / 0.35 | 0.050 / 0.050 | 47.3 / 45.9 | 5.68 / 5.81 |
| d5 DEM | 0.928 / 0.882 | 4.22 / 4.12 | 0.48 / 0.46 | 0.083 / 0.081 | 64.3 / 61.7 | 6.00 / 5.67 |
| d11, 1 shot | 1.54 / 1.40 | 1.68 / 1.63 | 1.69 / 1.73 | 0.56 / 0.55 | 47.5 / 41.7 | 5.93 / 5.85 |
| d11, 1,024 shots | 2.37 / 2.40 | 5.58 / 5.60 | 1.64 / 1.64 | 0.56 / 0.58 | 42.1 / 42.4 | 5.65 / 5.72 |
| d11 noiseless | 0.402 / 0.427 | 0.432 / 0.428 | 1.30 / 1.27 | 0.35 / 0.36 | 41.8 / 42.5 | 5.67 / 5.80 |
| d11 DEM | 7.79 / 7.72 | 64.7 / 64.2 | 1.70 / 1.70 | 0.59 / 0.58 | 62.7 / 61.9 | 5.66 / 5.57 |
| d21, 1 shot | 2.27 / 1.99 | 3.08 / 3.00 | 9.75 / 9.62 | 4.02 / 4.00 | 42.2 / 41.3 | 5.87 / 5.59 |
| d21, 1,024 shots | 7.10 / 6.84 | 32.0 / 32.2 | 9.69 / 9.71 | 4.00 / 4.04 | 42.2 / 41.3 | 5.65 / 5.71 |
| d21 noiseless | 2.33 / 2.32 | 4.00 / 3.96 | 7.43 / 7.39 | 2.52 / 2.49 | 41.2 / 41.6 | 6.08 / 5.78 |
| d21 DEM | 48.5 / 47.3 | 561 / 562 | 9.91 / 9.82 | 3.98 / 4.04 | 65.0 / 63.2 | 5.75 / 5.66 |

RSS added by the import, the same in both orders: plain `import sdim` 0.1 MiB (it loads names lazily);
package and public names 10.9 MiB for shots and noiseless, 19.3 MiB for DEM; Stim 4.7 MiB.

### `sys.modules`, checked after NumPy, import, build and call

- `numpy.random` is never loaded in Stim's cells, nor in sdim's plain import, shot and noiseless cells.
- **sdim's DEM cells do load it**, at import: `sdim/dem.py` line 385 imports it at module level. This
  differs from SDIM-PLAN-064, which expects neither tool to load it for an error model.
- numba is never loaded. sdim's import loads the standard `random` module, Stim's does not.

### Method and caveats

- Python 3.12.3, NumPy 2.5.5, Stim 1.16.0 wheel, native backend, Linux, AMD EPYC 9V74 with 2 vCPUs.
  One CPU, one BLAS/OpenMP/numba thread. The venv has editable-install path hooks.
- Only NumPy is imported before the clocks, and no grid helpers are loaded in the measured process.
  Inputs are written beforehand: the `add_gates` calls of `to_sdim`, replayed for sdim, and Stim text.
- Grid `rot-d*` circuits, rounds = d, depolarizing p = 0.001. Call: packed `sample_detectors`, one
  noiseless tableau shot, or the DEM. Build is not in the call time but is in the peak.
- Stim uses seed 12345. sdim is not seeded, so that no seeding loads a module.
- "sdim import" is the package plus the public names used. Plain import is a separate cell.
- 10 samples per cell per tool, no confidence intervals. Peak memory varies at most 0.22 MiB. Call and
  import times vary more (d5 single shot: sdim 0.94 to 2.05 ms, Stim 1.44 to 3.54).
- Shared VM. No sample had a test or build process seen before or after it. Other load is not checked.
- Outputs are not like for like: sdim noiseless rows include RESET columns, and sdim DEM mechanisms
  are fewer than Stim errors (d11: 7,592 against 24,485).

## Superseded: original base, `numpy.random` preloaded

Kept for the uncached figures until the new control is done. All values are medians of 5 fresh processes, as `sdim-first order / Stim-first order`.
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

## SDIM-PLAN-063: what could move out of `program.py` next

Acknowledged SDIM-PLAN-063 (22:55), 2026-12-30T22:59Z. This is a measured inventory. The moves are
**proposed, not implemented**, and have **no review yet**.

Method: record which definitions of `program.py` are entered (`sys.monitoring`, Sonnet 5.6, high effort;
no timing) during import, circuit construction and first call of the 6 baseline cases, on the original
base `7cc2786520121e1f93e1bfab7aa5b87921217a70`, native backend. "Unused" means no body in the group was
entered in any of the 6 cases. It does not mean unreferenced.

Of 469,110 source bytes, 398,871 are in 59 contiguous groups of unused definitions. The 8 largest hold
242,487. Priority is by bytes alone. Line numbers are those of the original base.

1. **94,620 B, lines 7204-8874, `Program` methods:** `_event_records`, `_event_detectors`, `_sums_key`,
   `_keep_sums`, `_kept_sums`, `_event_shots`, `_drawn_reference`, `_drawn_frame`, `_forward_sampler`,
   `_keep_packed_setup`, `_packed_frame`, `_native_fills`, `_packed_compute`, `_frame_shots`,
   `_keeps_fixed_reference`, `_composite_frame_shots`, `_fixed_outcomes`, `_run_fixed_reference`,
   `_fused_reference`, `_looped_reference`, `_fused_plan`, `_cache_start`, `_new_frame_cache`,
   `_cached_frame_shots`, `_cached_stream`, `_replayed_reference`, `_tableau_shots`, `_simulate_tableau`,
   `_run_tableau`, `_run_lazy_shot`, `_print_shot`, `_starts_in_basis_state`, `_sample_with_tableau`,
   `_shot_gate`, `apply_gate`, `_apply_pauli_table`, `_pauli_sampler`, `_native_noise`, `_noise_draws`,
   `_qudit_positions`, `_results_to_array`, `_combine_results`, `_combine_frame_run`,
   `_combine_detector_results`, `_build_ir`, `append_circuit`, `_with_zero_qudits`, `print_measurements`,
   `__str__`.
   Public: `apply_gate`, `append_circuit`, `print_measurements`, `__str__`. Tests patch `apply_gate`,
   `_build_ir`, `_composite_frame_shots`, `_drawn_frame`, `_fused_reference`, `_looped_reference`,
   `_new_frame_cache`, `_simulate_tableau`.
2. **34,200 B, lines 4647-5240:** `_seen_last`, `_frame_plan_bound`, `_shared_frame_cache`,
   `_frame_cache_bytes`, `_frame_plan_bytes`, `_frame_cache_items`, `_FrameCache`, `_stream_noise`,
   `_model_is_due`, `_odd_model_is_due`, `_affine_reference`, `_slow_choice_draws`, `_fast_choice_draws`.
   No public names. `_feedback_rewrite` and `_phase_shots` import `_FrameCache` at top level. Tests patch
   `_frame_cache_bytes`, `_model_is_due`, `_affine_reference`.
3. **28,206 B, lines 1006-1500:** `_record_fills`, `_frame_block_size`, `_table_arrays`, `_FrameRun`,
   `_FramePlan`, `_prepare_frame`, `_FrameStream`, `_run_frame`.
   No public names. `_feedback_rewrite` and `_phase_shots` import some at top level. Tests patch
   `_record_fills`, `_run_frame`.
4. **22,785 B, lines 1813-2229:** `_can_reuse_table_rows`, `_store_ir`, `_add_detector_entry`,
   `_fill_detector_caches`, `_sum_rows`, `_sum_of`, `_linear_sums`, `_store_detectors`, `_store_build_ir`,
   `_bulk_ir_fields`.
   No public names. `dem.py`, `_m2d.py` and `_program_ir.py` import some at top level. Tests patch
   `_store_ir`, `_sum_rows`, `_bulk_ir_fields`.
5. **22,205 B, lines 6816-7197, `Program` methods:** `_keep_records`, `_record_chunks`,
   `iter_measurements`, `_detector_sampler`, `_dem_array_sampler`, `_new_dem_cache`, `_array_sampler`,
   `_frame_array_sampler`. Public: `iter_measurements`. A benchmark patches `_keep_records`.
6. **17,067 B, lines 5911-6162, `Program` methods:** `_settle_reference`, `_take_reference`,
   `_run_added_up`, `_run_with_parts`, `simulate`, `_simulate`. Public: `simulate`.
7. **11,844 B, lines 2660-2879:** `_refuse_unknown_gates`, `_Operations`, `_references_in_range`,
   `_check_simulation`, `_sums_in_range`, `_params_need`, `_check_record_references`.
   No public names. `_phase_shots` imports `_check_simulation` at top level. Tests patch `_sums_in_range`;
   a benchmark patches `_check_simulation`.
8. **11,560 B, lines 2344-2567:** `_noise_columns`, `_noise_gate_count`, `_params_ids`,
   `_detector_expressions`, `_detector_batch`. No public names. `_program_ir.py` and `_m2d.py` import some
   at top level. No patches found.

Risks and limits:

- A moved function needs `sdim.program.<name>` kept. A patch of that name would not reach callers inside
  the new module. Moved methods must stay patchable on `Program`. Moved classes change `__module__`.
- Top-level imports of a moved name must become lazy, or the new module still loads. All DEM cases load
  `program.py`, even when the caller does not import `Program`.
- Other inputs, and the numba fallback, may use these paths. The patch search was textual and may miss some.
- Source bytes are not memory. No saving has been measured.
- Current base differs in this file only around lines 7 and 5082-5084, one line shorter after 5083.
