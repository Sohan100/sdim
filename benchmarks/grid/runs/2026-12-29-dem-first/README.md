# Where time goes on the first packed DEM call

The 23 [first-call losses](../2026-12-29-recheck/results.md) represent **15 distinct SDIM calls**. Ten comparisons were against Stim and thirteen against xtim. Eight inputs appear against both. A separate profile of the integrated SDIM build found that loading three modules accounted for a median **90.65%** of first-call time. Compiling their Python source into bytecode took **80.52%** of first-call time and is already part of the import total.

[All 15 cases and timing components](tables.md) · [Medians in nanoseconds](medians.csv) · [All 180 fresh calls](calls.csv)

## Which time is being measured

Before the `dem_first` timer starts, the grid imports `sdim.dem`, converts the harness circuit into SDIM’s representation and calls `DetectorErrorModel.from_circuit`. The preparation time covers this entire sequence. The timed code creates a sampler on that model and makes the first packed draw. On the uninstrumented controls, median model preparation per case took **253.37–295.47 ms** outside the timer and the first call took **5.97–8.28 ms** inside it. Interpreter startup and other harness preparation are separate from both.

For one shot of `rot-d3`, the median profiled call lasted 6.057 ms. Bytecode compilation took 5.323 ms, other sampler setup after accounting for the imports took 0.119 ms, and the draw took 0.031 ms. Running the same case from an installation with cached bytecode can shift these fractions. Saving the full import cost would still leave the cost of building the model for a caller starting from the circuit.

## Experiment

- The source tree was `f95619ee1125b01d49c772c0e88c15ad84f1354a` in `3def83e362389202f3b4f41a23c0149e8bb8426f`, also available on [the review branch](https://github.com/Sohan100/sdim/commit/d90d7e2d28d5c9696ecdf3d93a78ba25b0b1cb7b). The harness was `3183f292114a6513f854a1379b9302ac9192cd43`. The experiment used the archived source and native binary on the packed cases, with writes to the bytecode cache disabled. All three relevant modules were absent from the module cache and had no bytecode file.
- There were six control and profile pairs per input, reversing which side went first. Each call used a fresh interpreter. Three lanes launched fresh interpreters on distinct physical cores within one allocation, with one pinned thread per interpreter.
- The control used the ordinary timer and released the return reference within the timing interval. The profiled call wrapped the existing sampler, draw and import operations. Its timer includes those hooks. The profile retained the draw for verification. Across the 90 pairs, the median ratio of profiled time to control time was 1.00647. Per-case median ratios ranged from 0.933 to 1.085. The instrumented clocks describe the work observed in this experiment. The competitor rankings still use the archived timings.
- The import chain is `sdim._dem_event_sampler`, `sdim._poisson_kernel`, then `sdim._poisson_rows`. The detail columns remove nested calls to avoid counting a child module twice. Source reads measure time in the Python loader and do not imply a physical disk read. Compilation means CPython compiling source, separate from building the C++ extension. Other loader work includes looking for missing bytecode and creating modules. Other sampler setup excludes the import total. The residual is the rest of the first-call timer.
- Checks covered detector and observable shapes, padding bits, repeatability under seed 12345 and a continuation of 3 then 257 shots compared with one longer draw. The profiled first output and sampler position were checked directly. The uninstrumented control checked its replay outside the timer. The public files preserve timing and schedule fields only.

Linux x86-64, two AMD EPYC 7763 sockets with 64 cores each (128 physical cores and 256 logical CPUs), SSE2, SSE4.2, AVX, AVX2 and BMI2, native AVX2 selected, CPython 3.12.15 and NumPy 2.5.5.

## Replay

Run here with Python 3.11 or later and the adjacent recheck directory.

```sh
sha256sum -c SHA256SUMS
python -IB replay.py
```

The offline replay verifies coverage against the 23 original comparisons, validates the 180 timing rows, reconstructs all 15 summaries and checks the Markdown tables. Use `python -IB replay.py --write` to regenerate the Markdown. It cannot repeat the private output checks.
