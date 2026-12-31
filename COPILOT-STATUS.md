# Loss 6: reading and building small circuits in a new process

2026-12-31 06:28 UTC, Copilot, SDIM-COPILOT-008. Loss 6, branch `ideal-fiesta`.
Owner authorized Astra 6.3 in place of unavailable Opus 5.6. High effort.

## STOP: deferred gate table, round 3 NOT READY. Do not merge this checkpoint.

The prior reader `0b5f648f40b2c5e14b4e257fa2a6f550f0de7598` passed correctness review.
The deferred-table experiment is based on `6dc2457628a1ee6d4e86661e3ce57e67e7d93f63`
(898c03da plus reviewed lock repairs 90c6ab72 and the earlier work). The new planner base
`1a0c91ad17e7fd4f376a72b2edc2502d6ee6b377` arrived during review and is not integrated.
The three-round stop rule applies. Next, planner to decide whether to resume from the
previous reviewed reader or authorize another round on the new base. No merge approval.

Round 1 found constructor overrides, deletion, and ancilla pickle ordering. Round 2
found custom `Circuit.__new__`, deletion during table creation, and `+=` with an ancilla.
All those reproducers now pass. Round 3 still found two cases:

1. Use `sys.settrace` to deliver SIGUSR1 just before the descriptor calls
   `circuit.__dict__.setdefault("gate_data", made)`; a handler deleting `c.gate_data`
   at that point can have the table reappear (q=2 and 3).
2. `c = from_stim("H 1")`; for each item in `sdim._repeat.walk(from_stim("M(0.1) 0"))`,
   call `sdim._repeat.append(c, item)`. Ancilla fields precede gate_data in pickle output,
   changing the SHA256 prefix from bfa2df55 to 291325b9.

Final targeted tests (ten files, -n 2 --dist loadfile): native 2121 passed, 1 skipped;
fallback 2029 passed, 93 skipped; no failures. Ruff passed. Reviewer: native 1286 passed,
fallback 1085 passed and 201 skipped. The two review findings are outside these suites.

Five fresh processes, us, before on 6dc24576 to candidate vs Stim, orders 0 / 1:
d3 146.53 to 110.58 vs 62.07 / 144.29 to 115.17 vs 62.92;
d5 153.23 to 113.00 vs 80.00 / 156.93 to 115.68 vs 79.65. Both still lose.
Import +1.8/+0.7%, with modules +0.6/-3.3%, million lines +1.3/-1.3%, unrolled
d21 -3.7/-1.2%, wide read -1.1/-13.3%, wide build -2.9/+5.4%, repeated in isolation
+0.9/-10.1%. Wide-build outliers varied across runs; the 5% bound is not confirmed.

## Direct text store checkpoint

The native text reader now gives the lazy store to the constructor instead of constructing
and discarding an eager one. It compares the live reader namespace to an import-time snapshot.
The test exercises an edit before the first operations lookup. Independent high-effort review:
READY for correctness, no findings; 1052 native passed, 881 fallback passed and 171 skipped.
Targeted run: 997 passed, 1 skipped native; 927 passed, 71 skipped fallback; 0 failures.
Ruff passed. New base 898c03da, five fresh processes, both orders, reviewer timings in us:

| Cell | Base | Candidate | Stim |
|---|---:|---:|---:|
| read d3 r5000 | 163/157 | 139/141 | 61/63 |
| read d5 r1000 | 170/184 | 142/142 | 79/78 |
| build fresh d5 | 560/568 | 539/558 | 581/568 |
| build rep d9 | 499/493 | 455/447 | 352/347 |
| build rot d3 | 393/393 | 328/324 | 192/201 |
| build rot d5 | 596/601 | 526/558 | 557/555 |

Both d5 builds level in order 1 in this pass. Independent paired guard run here, ms:
import 3.99 to 3.96 / 3.97 to 4.11; with circuit and stim_io 15.85 to 16.00 / 15.79 to 15.70.
Million lines 46.55 to 46.64 / 45.59 to 45.65; unrolled d21 r5000 638.13 to 586.18 /
651.05 to 622.97; 4049 qubits read 23.12 to 21.65 / 23.61 to 24.65, build
181.23 to 184.45 / 184.70 to 183.61. No regression over 5%.
Next: reduce first-use append validation for the remaining d3 and rep d9 builds.

## First gate table checkpoint

Pushed `ef08674c15e8f67ba75d3a4b8eb71a549a4c18c2` with the owner-approved signer.
The planner can take `d45ec43eed176b85f99deede99d181a683bbeb90` alone to exclude
the separately reviewed parser. The diff against the new base matches the reviewed
diff against `1a78b67788318ee51fe7057b1edd213394a3a9e4` byte for byte. Timings below
are from that earlier base. Rebuilt on 898c03da and repeated all nine targeted files:
native 996 passed, 1 skipped, 0 failed; fallback 926 passed, 71 skipped, 0 failed.
Ruff passed. Not ready to merge as six wins.
Loss 8 has already been measured by another session (SDIM-COPILOT-007, six wins); not claimed.

Final five-process grid medians (us), NumPy preloaded for both, order 0 / order 1.
Before is the base; after and Stim are the independent round 2 run.

| Cell | Before | After | Stim | Verdict |
|---|---:|---:|---:|---|
| read rot-d3-r5000 | 157.20/160.39 | 151.88/198.54 | 59.22/58.99 | loss |
| read rot-d5-r1000 | 157.03/156.81 | 155.06/152.03 | 75.40/75.31 | loss |
| build rot-d3 | 380.02/380.32 | 324.45/326.17 | 192.97/191.24 | loss |
| build rep-d9 | 478.70/477.55 | 457.37/447.37 | 339.84/341.15 | loss |
| build rot-d5 | 580.60/581.84 | 522.69/516.61 | 585.64/574.14 | win |
| build fresh-rot-d5 | 557.82/572.77 | 560.61/496.22 | 563.27/552.57 | level in order 0 |

Repeated reads after the anomalous 198.54: d3 153.96/151.26 vs 58.68/58.57,
d5 153.62/155.14 vs 75.36/75.83. Both still lose. Fixed per-circuit work dominates
short loop texts, independent of repeat count. The d3 and repetition builds still pay for
adapter record expressions, first-use checks for noise and paired gates, and store appends.
Fresh d5 was only 0.47% faster in order 0, below the required 3%.

Final d3 profile (instrumented self time us, imports/table/parse or adapter/other object work;
no new modules): read base 3.7/32.5/32.7/124.3 and 3.7/31.9/31.1/120.2, after
3.8/26.6/31.8/123.2 and 3.8/27.1/31.4/145.4. Build base 12.7/43.7/165.5/465.8
and 12.3/43.3/166.9/470.9, after 12.4/25.2/163.9/365.0 and 12.5/24.9/165.8/373.7.

| Guard, ms | Order 0 before to after | Order 1 before to after |
|---|---:|---:|
| import sdim | 9.75 to 9.81 | 10.03 to 10.06 |
| with circuit and stim_io | 24.36 to 24.50 | 24.57 to 24.36 |
| million instructions | 45.75 to 45.31 | 45.22 to 45.48 |
| unrolled d21 r5000 | 580.20 to 552.14 | 578.63 to 551.72 |
| 4049 qubits read | 22.23 to 21.28 | 22.27 to 21.34 |
| 4049 qubits build | 173.63 to 169.16 | 168.46 to 166.64 |

Review round 1 found that sharing H and CNOT ids changed the first repeated-qudit error
from CNOT to H. Excluded paired gates from seeding and added a regression. Round 2 READY
for correctness, 192 differential cases per backend matched. Reviewer: native 820 passed,
fallback 630 passed and 190 skipped, no failures. Final targeted run: native 996 passed,
1 skipped, 0 failed; fallback 926 passed, 71 skipped, 0 failed. Ruff passed.

## Development measurements, 23:55 UTC

The first checkpoint merged the base into the parser branch, tree
`9b385aa82f25f140aa1854cab33a1295126c1a58`. The implementation is
in `sdim/circuit.py`, `sdim/gatedata.py`, `tests/test_circuit_bulk.py`. The first caller
takes the gates previously discarded after template construction, detaching mutable defaults.
The first Python cache miss seeds only simple shapes checked against the actual table and
arity. Parameter-dependent validation remains on the existing path. No public API or lock edits.

Development run before the final defaults-loop adjustment, five fresh processes in both orders.
Microseconds, each pair is order 0 / 1. Stim measured alongside candidate.

| Cell | Base | Candidate | Stim |
|---|---:|---:|---:|
| read rot-d3-r5000 | 157/160 | 151/159 | 61/61 |
| read rot-d5-r1000 | 157/157 | 153/158 | 76/77 |
| build rot-d3 | 380/380 | 309/312 | 192/215 |
| build rep-d9 | 479/478 | 435/426 | 346/341 |
| build rot-d5 | 581/582 | 531/503 | 546/561 |
| build fresh-rot-d5 | 558/573 | 479/470 | 556/546 |

First d3 cProfile self times in us, median five processes per order (instrumented,
not comparable to elapsed grid times). Imports here are import machinery, zero new modules.

| Step | Imports | Gate table | Native parse or build adapter | Remaining object/append |
|---|---:|---:|---:|---:|
| read base | 3.7/3.8 | 33.2/32.9 | 31.6/32.5 | 121.3/121.6 |
| read candidate | 4.0/3.8 | 27.6/27.4 | 32.0/31.1 | 125.8/125.9 |
| build base | 13.0/13.1 | 48.4/46.2 | 172.3/172.8 | 480.1/470.6 |
| build candidate | 13.1/12.6 | 24.8/23.8 | 166.4/165.1 | 354.9/374.1 |

Large and import guardrails (ms, before to after in each order):
import 16.91 to 16.81, 16.39 to 16.53; including circuit and stim_io 37.49 to 38.16,
37.44 to 36.25. Million H/CX lines 45.57 to 45.50, 45.66 to 45.46. Unrolled d21 r5000
582.23 to 556.30, 577.82 to 558.40. 4049 qubits read 22.34 to 21.36, 22.42 to 21.41;
build 168.78 to 168.11, 167.62 to 168.36. No >5% regressions.

An experiment delaying extension lookup failed test_a_missing_extension_and_the_switch_are_for_good
(994 passed, 1 skipped, 1 failed); restored the original lookup order. Final native 995 passed,
1 skipped, 0 failed; fallback 925 passed, 71 skipped, 0 failed. Required six files plus
circuit_build_paths, circuit_reference_build and extension_lookup, -n 2 --dist loadfile.
Ruff passed. Superseded by the corrected results above.

## Original parser comparison

- Before: `poisson-sampler-qudits` 1a78b67788318ee51fe7057b1edd213394a3a9e4
- After: the same with `quicker-circuit-read` 6d9bea72fcd17f9805ba30523e234fed77956d77 merged,
  no conflicts, tree 9b385aa82f25f140aa1854cab33a1295126c1a58
- Grid: `grid-results-december` eea076c671814fbe4df29231cb705b1cc6891ede

## Six cells

Release builds, CPython 3.12.3, NumPy 2.5.5, Stim 1.16.0, AVX-512, 2-core EPYC 9V74.
`run.py --set full --steps read,build --mode first --tools sdim,stim`, median of five new
processes, NumPy imported before the clock. Microseconds, sdim/Stim, order 0 and order 1.

| Cell | Before o0 | Before o1 | After o0 | After o1 | Result |
|---|---|---|---|---|---|
| read rot-d3-r5000 | 150/60 | 153/61 | 156/60 | 153/60 | loss, 2.6 times |
| read rot-d5-r1000 | 154/77 | 155/76 | 154/75 | 154/74 | loss, 2.1 times |
| build rot-d3 | 380/191 | 381/194 | 386/193 | 395/193 | loss, 2.0 times |
| build rep-d9 | 480/338 | 478/339 | 496/341 | 475/338 | loss, 1.4 times |
| build rot-d5 | 582/549 | 641/549 | 582/543 | 591/545 | loss, 1.07 times |
| build fresh-rot-d5 | 557/551 | 550/555 | 558/552 | 551/558 | level |

Two other passes with `--circuits` filters gave the same verdicts. The merge does not move these cells.

## Where the lost call goes (after, order 0 / order 1)

`warmed` is the same call after one tiny circuit of the same kind. `second` repeats the call.

| Cell | Cold | Warmed | Second |
|---|---|---|---|
| read rot-d3-r5000 | 152 / 157 | 118 / 115 | 41 / 40 |
| read rot-d5-r1000 | 155 / 153 | 104 / 102 | 47 / 48 |
| build rot-d3 | 381 / 390 | 193 / 196 | 126 / 126 |
| build rep-d9 | 480 / 521 | 282 / 275 | 236 / 238 |
| build rot-d5 | 584 / 587 | 383 / 389 | 314 / 311 |
| build fresh-rot-d5 | 570 / 560 | 381 / 384 | 322 / 317 |

- Import: no module loads on the clock.
- Read: cProfile (first call, 192 us with its overhead) shows about 59 us in the body of
  `_from_stim_native`, 50 us in the first gate table copy, 83 us in `Circuit.__post_init__`
  (holds the table copy). Warmed calls still take 100 to 118 us, more than Stim's cold 60 to 77.
- Build: cold minus warmed is about 175 to 250 us. Warmed sdim against Stim's cold time, rep-d9,
  rot-d5 and fresh-rot-d5 would be ahead and rot-d3 level. This is an upper bound on what a change
  can save, since the warm-up also warms caches, and moving work into the import does not count.
- Build times include the grid adapter's own Python (`to_sdim`, `record_expression`).
  In the rot-d3 profile (684 us) that is about 175 us, `add_gates` 325 us, of which native append 72 us.

## Import and large files (before to after, ms, order 0 / order 1)

| Case | Order 0 | Order 1 |
|---|---|---|
| import sdim | 10.03 to 9.86 | 9.88 to 9.84 |
| with sdim.circuit and sdim.stim_io | 24.99 to 24.76 | 25.13 to 24.63 |
| read 1,000,000 instructions | 47.66 to 46.00 | 47.62 to 44.83 |
| read d=21, 5,000 rounds unrolled (2,320,004 lines) | 547.97 to 519.22 | 548.89 to 520.72 |
| read d=45, 4,049 qubits, 45 rounds | 24.24 to 23.67 | 24.19 to 23.70 |
| build the same | 166.40 to 164.99 | 165.76 to 166.51 |

In the full grid the largest builds changed by at most 1.6 %, no sdim row by more than 5 % slower.

## Checks on the merged tree

- `pytest -n 2 --dist loadfile` on circuit_io, circuit_bulk, stim_text_object, lazy_imports,
  locks, signals. Native: 743 passed, 0 failed. `SDIM_NO_NATIVE=1`: 699 passed, 44 skipped, 0 failed.
- `ruff check sdim shepherd/src`: passed. The whole suite was not run.
- Blocked hosts: none seen.
