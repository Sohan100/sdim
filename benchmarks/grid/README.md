# The benchmark grid

One script times every step of sdim against Stim, PyMatching, xtim and QuickQudits, with the loop
of long circuits kept. `cells.py` says what is timed, `run.py` times it, and `wins.py` makes the
win table.

```bash
export GRID_PYTHON_STIM=/path/to/venv-stim/bin/python       # stim 1.16.0, pymatching 2.4.0
export GRID_PYTHON_XTIM=/path/to/venv-xtim/bin/python
export GRID_PYTHON_QUICKQUDITS=/path/to/venv-qq/bin/python
python benchmarks/grid/run.py --set quick --out quick.jsonl     # about a minute
python benchmarks/grid/run.py --set full --out warm.jsonl       # hours
python benchmarks/grid/run.py --set full --mode first --out first.jsonl
python benchmarks/grid/wins.py warm.jsonl first.jsonl > wins.md
```

The environments are the ones of [`../compare/README.md`](../compare/README.md). sdim runs in the
Python that runs `run.py`, or in `GRID_PYTHON_SDIM`, and is timed from `--sdim-repo` (this
checkout). That checkout needs its compiled part (`pip install -e .`), and the run refuses it
otherwise unless `SDIM_NO_NATIVE=1` is set. To time another commit, make a worktree of it, build
it there and pass `--sdim-repo`.

## Cells

A cell is (circuit, step, batch, output).

- Steps: `build` (operation list to circuit object), `read` and `loop_dem` (text that keeps
  `REPEAT`), `dem`, `frame_setup`, `frame_first`, `frame_sample`, `measure_first`, `measure_sample`,
  `dem_setup`, `dem_first`, `dem_sample`,
  `decoder_setup`, `decode`, `one_shot` and `one_shot_again`.
- Batches of the shot steps: 1, 64, 1,024, 65,536 and 1,048,576 shots, or `--batches grown`, the
  batch of the first 2.1 measurements.
- `frame_first` and `dem_first` time compiling a sampler and drawing its first batch together, from
  the circuit or model object, at 1, 1,024 and 65,536 shots, bit-packed only. One tool may compile
  less and leave that work to the first sample, and only the sum compares them. They are shot steps,
  so the time is per shot. Run them with `--mode first` for a new process each time.
- `measure_first` times the measurement sampler and its first batch together. It takes the usual
  batch sizes and output forms. Use `--steps measure_first,measure_sample` to see the cost of
  starting a sampler and the cost of drawing from a prepared one side by side.
- Output: `default` is one value per detector in the smallest type the tool has (sdim's
  `dtype="auto"`, Stim's bool), `packed` is bit-packed. `int64` is what sdim returns when asked
  for nothing. Only sdim runs it.
- A call whose output is over `--max-gb` is "too large" for every tool alike.

## How a time is taken

- Every tool runs in its own process and Python, one circuit at a time, pinned to as many CPUs
  as `--threads`. Both orders of the tools run.
- Mode `warm`: one call is thrown away, then five samples. A sample of a fast call holds enough
  calls to last 20 ms. Times are seconds per call, or per shot for shot steps.
- Mode `first`: each sample is the only call of a new process, after its imports and the inputs of
  the step were made. Compiled numba code cached on disk stays between processes.
  The run starts by dropping the page cache and importing each tool once, since a first call's
  memory and time depend on how the cache holds the libraries. That needs root on Linux. The header
  of the results says `page_cache` "dropped" or why it was kept.
- sdim keeps work on its objects, so its setup, error model and one-shot cells build a new input
  before every call. The other tools keep nothing and reuse one input.
- A call slower than 30 s is sampled once.
- A repetition may take 60 s (`--rep-limit`) and a cell 5 minutes (`--timeout`), set-up included.
  A cell whose one call is longer than a repetition, or that is not done in time, is "over the
  limit", and its record holds the last time. A cell may hold fewer samples or calls to stay
  inside the limits.
- The large circuits run last.

## What is built outside the clock

- `dem_setup` and `decoder_setup` get a model made anew before every call. Stim and PyMatching
  parse it from text, sdim builds it from a circuit.
- `measure_first` starts from a fresh circuit for each call. The clock includes making the
  sdim program or Stim sampler and returning the records. QuickQudits builds its tableau in the
  timed call. Each worker loads NumPy and the tool before timing. A separate process collects
  versions so that asking for them cannot prepare a sampler in the timed process.
- `frame_setup` and `one_shot` get a circuit made anew before every call, parsed from text for Stim
  and built from the operation list for sdim and QuickQudits.
- xtim takes text only, so its `frame_setup` and `dem_setup` parse inside the clock. That counts
  against xtim.
- The samplers and decoders of `frame_sample`, `measure_sample`, `dem_sample` and `decode`, and
  the circuit of `one_shot_again`, are made once, before the clock.
- `decode` gives every tool the same detector rows, drawn by Stim, each in its own format (bytes
  for sdim, bit-packed for PyMatching). At 1 shot the calls go through 1,024 rows in turn. This
  needs Stim in sdim's Python. At q > 2, or without Stim, the first run draws the rows from its
  own sampler and saves them in `GRID_ROWS_DIR` (by default a folder of the temporary directory),
  and later runs load them. Compare two versions of sdim with the same folder, or the win table
  marks the rows as different shots.
- In warm mode, a one-shot step without a separate preparation function is timed call by call
  over 20,000 calls (`--one-shot-calls`), because some samplers draw ahead. The mean decides
  the verdict. Steps with per-call preparation use the ordinary repetitions, keeping that
  preparation outside the clock.
- A first call is timed with the rival's packages loaded for both sides or for neither. Both
  `decoder_setup` cells import `pymatching` before the clock.
- For `measure_first`, `measure_sample` and `one_shot`, sdim writes a column for every RESET
  as well as every M. Stim writes one for every M only.
  `wins.py --reference sdim_measured` makes the table of sdim without the RESET columns, where the
  commit has that option, beside the default table with every column.
- `script` is a whole small script in a new process, timed from outside, Python's start included:
  the imports, a model from the circuit's text on stdin, the decoder and one decoded shot. Both
  sides get the same shot. It has no memory row.
- Peak memory is the resident peak of the process around a cell, on Linux only. Elsewhere it is
  not measured.
- `--threads 1,4` also times four threads. Each thread count is a run of its own, and Stim and
  PyMatching use one thread whatever it says.

## The win table

`wins.py` holds sdim against each tool, cell by cell. A row is won when sdim's median is at least
3 percent faster in both orders. Every other row is listed, and so is every sdim cell with no
time. sdim's `default` time is held against the other tool's fastest form. Peak memory has rows of
its own, from mode `first` only, where a process has run nothing else. It compares the same forms
of output only, shows what the step added next to the peak of the process, and lists sdim's int64
output in a table of its own.

`wins.py --reference sdim_method_phase` (or `sdim_reference_phase`) makes the table of sdim
with `method="phase_space"` or `reference="phase_space"` at odd q, against every tool, sdim's
defaults included. The default table leaves those two out.

## Peak memory in stages

    python benchmarks/grid/stages.py first.jsonl --out stages.jsonl
    python benchmarks/grid/stages.py --table stages.jsonl

For every cell of a first-call run that sdim does not win on memory, this starts one process per tool and
gives what the cell adds (`d`) next to the total, after everything it loads is loaded. The `(+N)`
of the win table is not `d`, since it also counts what the call itself imports.

## What is still lost

    python benchmarks/grid/lost.py > lost.md

Lists every row sdim does not win, from the newest results in `runs/`, each with the group of work that
has to win it. It ends with status 1 and names the rows that no group covers.

## Slower than a base

`slower.py --base base.jsonl --new new.jsonl --base-repo ... --new-repo ...` names the cells of one
sdim that are slower than another's, on one machine. The two files only pick the cells to look at.
A cell is called slower only after it is timed again, base and new in turns (ABBA), a fresh process
for each, six pairs, and only if the new side is more than 3 percent above the base in both halves.
Comparing two grid runs is not enough for this. In one comparison of 251 cells the files put 43 on
the list and 6 stayed. With one shot a call, the same code timed against itself can be 15 percent
apart in one half, so look again at a cell that just passes the limit. `--new-env NAME=VALUE` sets a variable for the
new side only, to hold a sampler switch against the base's default.

## The speed check

`speedcheck.py` times a few cells of sdim and of Stim (PyMatching for decoding) on the same
machine and compares the ratios with `speed_baseline.json`, so a slow machine does not fail it.
A cell is slow at 1.3 times its baseline ratio in both orders, and again when it is timed a
second time. A job of `canary.yml` runs it, and nothing waits for it. A planted slowdown of
1.5 times in the frame sampler turned both frame cells slow and no other.

The baseline was written on a Xeon, with sdim held to AVX2. Ratios shift with the CPU, so write
it again from a run on CI's runners (`--update`) before the check blocks anything.

## Adding a tool

Add one file, `tools/<name>.py`, as `api.py` describes. Nothing else changes.
