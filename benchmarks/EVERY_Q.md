# Which calls speed up at each dimension?

The [benchmark](bench_every_q.py) runs 41 operations at ten dimensions. The primes are
2, 3, 5, 101, 65537 and 2147483647. The composites are 4, 6, 36 and 2147483646. Here q
is the dimension of a qudit. The code distance and number of rounds stay fixed across q.

## Reproduce the table

Build and install the SDIM and Shepherd wheels from the same revision, with NumPy, Numba,
PyMatching and the benchmark dependencies in that Python environment. Use the same
checkout for the scripts. Install the wheels with bytecode compilation enabled
(for example, `uv pip install --compile-bytecode`). The child interpreters read existing
bytecode and leave the cache unchanged. Otherwise a lazy import can include the cost of
compiling a module on every first call. The JSON records how many installed SDIM and
Shepherd sources have cache files when the run starts. A warning indicates missing files.
These counts check presence only. Use a clean installation to avoid stale files.

Run from the repository root.

```sh
export SDIM_REQUIRE_NATIVE=1
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -P benchmarks/bench_every_q.py --runs 5 --later 9 --json all.json
python -P benchmarks/report_every_q.py all.json > every-q.csv
```

One process can cover the whole table. For separate cores, pass one `--q` per invocation
and use a different JSON file for each. Supply those files together to the reporter. It checks
that package versions, available wheel records, bytecode counts, settings and repetition
counts agree and each cell occurs once. For a small check, use `--q 2 6 --steps frame_one frame_batch --runs 1 --later 3`.
This prints a partial table. The CSV reporter requires a complete run.

## Reading a row

* Each timing process sets up one operation at one q. The first time includes the work that
  call triggers, such as loading a module on demand, preparing a plan or compiling a decoder.
  Fixture construction and the imports it needs precede the clock. In particular, a first call
  to a compiled sampler starts with the sampler in hand. Whole-process startup is excluded.
* All times are wall-clock microseconds. Each of five fresh interpreters records ten calls
  on the same input and state. For each interpreter we take call one, call two, the sums of
  calls 1–2, 1–3 and 1–10, and the median of calls 2–10. Each column reports the median of its
  five values. Short checks leave a total blank if they stop before that call. Results are
  checked and released outside the clock.
* One additional, untimed process traces the Python implementation on all ten calls.
  The CSV lists the first route and each distinct later route in order of appearance.
  The JSON retains the observed calls and individual times in nanoseconds. A native call
  can decline a request, so a trace of that call alone does not establish which code returned
  the result. A label describes the most specific route observed at the Python boundary.
  A DEM cache hit requires a successful match in that trace. Without this evidence the
  label stays general, including when reading older JSON files.
* The seed is 41971 for Python and NumPy and for samplers with a seed parameter. The
  command shortcut for `sample` and the two full decoder studies use fresh entropy.
  In particular a decoder can see different syndromes in the tracing and timing runs.
* A blank time has a reason. It is never scored as a speedup. Packed bits need q = 2.
  Line conversion, the T gate fixture and the decoder tasks have prime-dimension
  requirements. Direct DEM construction uses `check_dimension_prime=False` for these
  fixed-detector Clifford circuits at composite q. An explicit limit on the number of lines
  in a mechanism is reported as a limit, with the diagnostic. Other errors stop the run.
* Compare two revisions on the same hardware, with the same interpreter, CPU affinity
  and thread settings. These rows locate dispatch differences. They do not by themselves
  measure a gain against another revision or a different simulator.

## Workloads

| Steps | Input and timed work |
| --- | --- |
| `build` | Convert the prepared surface memory description to a circuit using batched gates. |
| `read_flat`, `read_loop` | Read 100 rounds of a single-qudit shift fault at probability 0.005, a measurement and reset, and one detector. One text spells out all the rounds and the other uses a loop. |
| `cli_*` | Run the command in the interpreter, including opening input and writing output. Sample one shot of the quiet text below. Detect one shot or export a DEM from the loop above. |
| `*_text` | Use a program made from 100 copies of a reset, H and controlled addition followed by two measurements. The circuit starts unread. Compare simulation, tableau sampling and default measurement sampling. |
| `simulate`, `tableau`, `measure_*` on built circuits | Use a distance-3 surface memory for three rounds. The simulation, tableau and default one-shot calls are noiseless. The noisy calls use depolarization at 0.001. Compare default integer width with the automatic choice for 1,000 shots. |
| `frame_*` | Draw detectors and observables on the noisy surface memory using `dtype="auto"`. Compare a single shot, 1,000 shots and 16,384 shots, packed output, and the DEM method. The ordinary frame propagates changes forward. |
| `dem_*` | Build the detector error model from the same noisy circuit with the default backward sweep. Time the line and generator exports, compilation, and single, dense, packed and sparse sampling separately. The shift export uses the loop input. |
| `xdem_*` | Use a length-3 repetition memory with three rounds, a T layer and noise at 0.001. Measure model construction, compilation from the model and directly from the circuit, and draws of one or 1,000 shots. |
| `matching_*`, `union_find_*` | Use a distance-9 repetition memory for 100 rounds at probability 0.005. Compile a fresh decoder, decode the same 1,000 sampled rows, or run a whole batch. The first whole batch includes task creation, identification and worker setup. Later batches reuse the worker. |
