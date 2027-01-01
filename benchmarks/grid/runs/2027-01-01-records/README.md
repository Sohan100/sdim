# Sampling records, frames and error models on 1 January 2027

SDIM returned the first batch from an existing program faster in 14 of 48 fresh-process
comparisons. After warm-up it won all 48. Building the sampler and returning a first batch
together gave 20 wins out of 48 in a fresh process and 25 after warm-up. These counts use
one output column per measurement. SDIM's largest time and peak memory losses are against Stim.

## Comparisons with the same measurement columns

Each entry gives wins, ties and losses for SDIM. For measurement records this table uses
`sdim_measured`, which omits RESET columns. It uses `sdim` for detectors. The two record
settings are alternatives and never count twice. Cases vary in circuit, shot count, step,
output type and competitor. Each competitor covers only the steps it can run.

| Other tool | Cases | Fresh process | Warm | Peak memory |
|---|---:|---:|---:|---:|
| Stim | 92 | 28 / 2 / 62 | 67 / 2 / 23 | 0 / 1 / 91 |
| QuickQudits | 16 | 16 / 0 / 0 | 16 / 0 / 0 | 16 / 0 / 0 |
| xtim | 12 | 12 / 0 / 0 | 12 / 0 / 0 | 4 / 6 / 2 |
| All | 120 | 56 / 2 / 62 | 95 / 2 / 23 | 20 / 7 / 93 |

| Step | Cases | Fresh process | Warm | Peak memory |
|---|---:|---:|---:|---:|
| Build measurement sampler and draw (`measure_first`) | 48 | 20 / 1 / 27 | 25 / 2 / 21 | 8 / 0 / 40 |
| Draw from an existing program (`measure_sample`) | 48 | 14 / 1 / 33 | 48 / 0 / 0 | 8 / 0 / 40 |
| Build frame sampler and draw (`frame_first`) | 12 | 10 / 0 / 2 | 10 / 0 / 2 | 2 / 4 / 6 |
| Build error model sampler and draw (`dem_first`) | 12 | 12 / 0 / 0 | 12 / 0 / 0 | 2 / 3 / 7 |

The distinction between the measurement steps matters. Libraries differ in how much preparation
they do at sampler creation and how much they defer until the first draw. Use `measure_first` for
the total from a fresh circuit. The calls start after imports and construction of the input.
For `measure_sample`, SDIM has a program and Stim has a compiled sampler before the clock starts.
QuickQudits builds a fresh tableau inside the timed call in both measurement steps.
One packed shot from an existing program on rot-d21 in a fresh process took 10.07 and
10.15 ms with SDIM, 1.24 and 1.21 ms with Stim. These figures only cover the draw.
After warm-up a packed `measure_first` on rep-d9 took 176 and 178 µs for one shot with
SDIM, 37 and 37 µs with Stim. At 1,024 shots SDIM took 229 and 231 µs, Stim 289 and 289 µs.

## Effect of the record setting

The ordinary setting includes RESET columns, which can make the output wider than a
competitor's. On rot-d21, for instance, the two widths are 19,362 and 9,681. Omitting those
columns also changes which SDIM implementation handles the call. The counts below cover
the 96 measurement comparisons alone, across both measurement steps.

| Columns returned by SDIM | Fresh process | Warm | Peak memory |
|---|---:|---:|---:|
| Measurements and resets | 58 / 17 / 21 | 80 / 0 / 16 | 16 / 0 / 80 |
| Measurements | 34 / 2 / 60 | 73 / 2 / 21 | 16 / 0 / 80 |

Using SDIM's ordinary setting and including the 24 detector comparisons, `wins.py` gives
the following two groups.

| Setting | Fresh process | Warm | Peak memory |
|---|---:|---:|---:|
| Build sampler and draw, all three steps | 62 / 8 / 2 | 54 / 0 / 18 | 12 / 7 / 53 |
| Existing program or sampler | 18 / 9 / 21 | 48 / 0 / 0 | 8 / 0 / 40 |
| Both | 80 / 17 / 23 | 102 / 0 / 18 | 20 / 7 / 93 |

## Coverage and method

- SDIM 2.0.1 at `637af0543c44328348737a8ef31e85e0d65b9ac1`, native AVX2.
  The grid and its adapters were at `1d031c9238bae23653047f5b088f091a0b0b01a7`.
- Linux x86-64, two AMD EPYC 7763 processors with 64 physical cores each and 256 hardware
  threads in total. The grid reported SSE2, SSE4.2, AVX, AVX2 and BMI2. Sixteen groups
  ran concurrently on a dedicated node. Each ran one tool at a time on a distinct pinned
  CPU with one thread. The OS page cache was retained.
- CPython 3.12.15 and NumPy 2.5.5 throughout. Installed packages were Stim 1.16.0
  (SSE2 module), xtim 4.4.0 (xtim-engine-19, ISA unreported) and QuickQudits 1.0.1
  with Numba 0.68.1. Each worker imported NumPy and its own tool before timing.
  Separate processes collected package versions.
- The measurement circuits were rep-d9, rep-d81 and rot-d3, d5, d11 and d21 at q = 2,
  with 1, 64 and 1,024 shots. The fresh-ancilla surface circuits at d = 5 and 11 ran at
  q = 2 and 3 with 1 and 64 shots. QuickQudits ran only on these fresh-ancilla circuits.
  Stim ran the qubit circuits. Detector sampling used rep-d9, rot-d5 and rot-d11 with
  1 and 1,024 packed shots. The two orders reversed tool execution within each group.
- Additional SDIM records cover rot-d11 at q = 3 and 5 and rot-d21 at q = 3 and 65,537.
  No competitor timing is inferred there. Only SDIM has int64 measurement rows. Those
  are kept for cost comparisons within SDIM. This is a selected set of the grid.
- Each fresh time is a median of five new processes per tool and order. Peak resident
  memory and the increase since before case preparation use these processes. Both
  include preparation. Warm times use five samples per order except for one-shot steps
  without per-call preparation, which average up to 20,000 calls to account for
  read-ahead. The grid stops earlier when the time limit is reached. Warm `measure_first` keeps preparation of a fresh
  circuit outside the timed call. xtim takes text and includes its parsing cost.
- A win requires a time or memory use at least 3% lower in both orders. A loss requires
  at least 3% higher in both orders. The tie category includes split orders. For time,
  the grid compares the unpacked `default` with the rival's fastest available form,
  including packed output. Packed rows compare only packed outputs. Memory always
  compares the same form. Equal columns can therefore still differ in representation.

## Checking the tables

[Measurements](measurements.csv) gives the time in microseconds per batch, peak and added
memory in MiB, the sample count and calls for each tool and order. The optional median call
is in microseconds. [Comparisons](comparisons.csv) gives both sides in both orders, from
`wins.py` for each reference, restricted to external competitors. The ratio is the geometric
mean of the two rival-to-SDIM ratios. Values above one favour SDIM. Verdicts use the two
orders separately. Run `sha256sum -c SHA256SUMS` and `python verify.py` in this directory
to check file integrity, comparison coverage, units, ratios and verdicts.
