# Comparison on circuits with T gates

sdim against Clifft, Tsim, xtim and lagsim, apart from the grid of `../grid`, whose warm timing
loop it uses.

| File | What it holds |
|---|---|
| `circuits.py` | the circuits, as Stim text |
| `tools.py`, `records.py` | one adapter per tool |
| `law.py`, `law_records.py` | each tool's output law against exact enumeration |
| `refusals.py` | circuits `sdim.magic` refuses, with Clifft's and Tsim's times |
| `calls.py` | whole calls from the text and prepared samplers, in `results/calls.md` |
| `run.py`, `report.py` | the timings, and the tables with the list of losses |
| `results/` | the law tables, the raw timings and `tables.md` |

Each tool has its own environment, with wheels only: `clifft==0.15.0`, `bloqade-tsim==1.1.0`,
`xtim==4.4.0`, `lagsim==0.1.0`. sdim is built from its checkout. `run.py --tools tools.json`
takes `{"label": {"python": ..., "adapter": ..., "env": {...}}}`.

## Run

```bash
python law.py sample TOOL --out DIR      # in each tool's Python
python law.py check --out DIR
python run.py --tools tools.json --out one.jsonl --threads 1
python run.py --tools tools.json --out rec.jsonl --kind records
python run.py --tools tools.json --out four.jsonl --threads 4 --repeats 3
python report.py one.jsonl rec.jsonl four.jsonl > tables.md
```

## The runs in `results/`

Made on 2026-12-23 on a 4-core Intel Xeon with AVX-512, with nothing else running.

| Label | Commit |
|---|---|
| `sdim_int` | `750c0bfe` of `upgrades-2.1` |
| `sdim_tg` | `c88910c9` of `faster-t-gate-circuits` |
| `sdim_2c` | `2c6c7887` of the same branch, in the d = 7 and shared-state runs |

`_avx2` holds sdim's native kernels and numba to AVX2 (`SDIM_NATIVE_ISA=avx2`,
`NUMBA_CPU_NAME=haswell`) and Clifft with `CLIFFT_FORCE_ISA=avx2`. xtim 4.4.0 has no AVX-512
code. Tsim compiles for the host through numba and XLA and was not held back.

## Clifft's settings

`results/one_thread.jsonl` and `four_threads.jsonl` use Clifft's defaults. Clifft shares a state
between shots only when `sample()` is told to, and that makes it faster on many circuits.
`clifft_share` passes `sharing=True` and `clifft_recon` also compiles with `reconstruction=True`.
`results/clifft_shared_states.jsonl` holds them against sdim on one thread. Quote sampling wins
from that run. There is no four-thread run with these settings.

The d = 7 circuit (74 qubits, 127 T gates) is `built_cultivation_d7_fixed` of
`benchmarks/bench_magic_order.py` on the branch `fewer-active-qubits` at `d30d5fc0`. It is not the
published 80-qubit circuit. With `reconstruction=False` Clifft's width on it is 19, against 8 by
default, and it did not finish in the time allowed.

## What is equal and what is not

- Every tool returns detectors and observables as one byte each, against a noiseless reference
  shot.
- "Post-selected" keeps the shots in which no detector fired. xtim's detector sampler has no
  post-selection, so its row samples every shot and then filters.
- Peak memory is that of a whole "first" process, imports included.
- lagsim takes the list of gates as it is and has no compile step. It has no noise, no detectors
  and no T gates, so it only has the record circuits.
- sdim and xtim take circuits whose T rotations commute and whose detectors are fixed without
  noise. Clifft and Tsim take any. Tsim has no `CH`.
- In the law check, Clifft and Tsim report raw parities. With its reference flags on, Tsim 1.1.0
  draws a new reference shot in each call, so a random detector can differ in sign from call to
  call.
- Spread is large in many four-thread cells (135 of 590 above 25 percent, 76 of 1,156 on one
  thread). Read small four-thread gaps with care.

## Published numbers that were not measured here

QuaSARQ needs a GPU and was not installed. Its authors report up to 105 times faster than Stim on
an RTX 4090 ([arXiv 2603.14641](https://arxiv.org/abs/2603.14641)).
