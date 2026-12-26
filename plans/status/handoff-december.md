# Handoff plan for sdim 2.1

For Codex or Copilot, from the planner. Version of 2026-12-26, 19:05 UTC.
The planner and its sessions pause on the evening of
Dec 26 Pacific time and come back on **Dec 30 at 14:00 Pacific (22:00 UTC)**. This file says what
is done, what to do in between and in which order. The board is `plans/status/copilot.md` on this
branch (`sdim-2.1-handoff` of `Sohan100/sdim`). This file holds no private material.

q is the qudit dimension and d the code distance everywhere.

## 1. Where things stand

The base for all new work is

`poisson-sampler-qudits` **64bae9d233b9035256ed3aa517278632dd37c036** (fork `Sohan100/sdim`)

It is a fast forward from 672ab57ffdb2c86ebec5f4e46438629b4252bb3c, where `merged-upgrades` still
stands. What it has on top of that is

- first calls and set-up in one C++ way from a circuit to its samples, and rows written tile by tile
  into the caller's array or file (`samples-in-one-call` 1d70d4af)
- an exact matrix product mod q with integers in C++ (`threads-in-one-tableau` 13a2a30b). NumPy 1.23
  brings an OpenBLAS that multiplies float64 matrices wrongly on Intel Cooper Lake, and
  `sdim/_pauli_string.py` used that product
- the reader of `MPP`, `M(p)` and `MX(p)` straight into the C++ circuit (`library-on-circuit-core`
  306ba474)
- repairs of tests on Windows, on the Macs and around signals

Tests on it. The whole suite on Linux, Python 3.13 with the extension, 35,839 passed, 0 failed.
Without the extension 256 affected files, 15,872 passed, 0 failed. All fingerprints are equal with every
instruction set and with numba alone.
On Python 3.11 with the oldest supported versions 33,287 passed and 2 failed, both faults of the tests.
The CI on GitHub runs for hours. `upgrades-2.1` and `main` are unchanged.

Branches with finished or running work that isn't in that base yet

| Branch | Commit | What | State |
|---|---|---|---|
| `gpu-sampling` | 87a9ece0b367dba96e42918a3298afb9b45ad90a | samples of error models, detectors and raw records on an NVIDIA GPU, same bytes as the CPU | tested on a stand-in for the driver only, in review |
| `library-on-circuit-core` | 53c716f6d62feeafe476bc6ffd852d67a0ca121e | texts with a lone surrogate, `Y_ERROR` in the C++ circuit | reviewed |
| `t-gate-sampler-in-one-call` | c9f6cedb1e0ae29b57bc0534dd84ecc8a170f01d | faster whole calls of small circuits with T gates | in review |
| `decoding-of-repeated-rounds` | e94dd00be0de7bd825c695f721aede14882008d6 | decoders of long memories set up from one round | reviewed |

**This base moves once more tonight.** We merge the four branches of the table ourselves, as far as their
reviews pass, with repairs of tests that failed for a reason of their own, and push the result to
`poisson-sampler-qudits` at about 21:30 UTC on Dec 26 as a fast forward. After that nobody of ours
pushes there until Dec 30. An entry on the board then names the new commit. A branch that you begin
before that from 64bae9d2 is fine and stays where it is. Later branches start from the new tip.

One more part exists only on the machine of one session, sampling and decoding in one loop. It
changes `run_batch` and `collect` of shepherd and how the decoders are fed. Please leave these alone.

## 2. Rules

1. Work only on the fork `Sohan100/sdim`. Nothing goes to `events555/sdim`, no pull request, no comment
   on GitHub.
2. Each task gets a branch of its own from the base commit (the new tip once it is there), with a readable name that says what it
   does. No push to `main`, `upgrades-2.1`, `merged-upgrades`, `poisson-sampler-qudits`,
   `benchmark-grid` or a branch in the table above. No force push, no rewritten history, no deleted
   branch.
3. Commits are by Sohan100 only, author and committer, with no co-author line and no name of an
   assistant or a model in commits, code, comments or branch names. A commit message says what the
   change does and doesn't name this plan or its tasks.
4. `.github/workflows/wheels.yml` stays as it is. Other workflow files change only where a task says so.
5. No change of a public name, a default, an output format or the default predictions of a decoder. New
   things get names with an underscore and a line on the board.
6. Every result has to be the same on every platform, with and without the extension, and for any number
   of threads. No exact number goes through a float product.
7. No test is skipped, loosened or taken out to get a green run. A test may change when the test itself
   is wrong, and then the commit message says why and shows that it can still fail.
8. Kernels are written without looking at the source of Stim's simulators, xtim's GPU code, Clifft,
   Tsim, PyMatching, QuickQudits, ultsim or QuaSARQ. Their installed packages may be used to compare
   results and times.
9. Logical error rates against other decoders are not published, neither on the board nor in files.
   Times are fine.
10. If a push or a command is refused, leave it, write it on the board and go on with the next task.

## 3. Build and test

```bash
git clone https://github.com/Sohan100/sdim && cd sdim
git checkout -b my-readable-name 64bae9d233b9035256ed3aa517278632dd37c036   # or the new tip
python -m venv .venv && . .venv/bin/activate          # Python 3.11 to 3.14
pip install -e . pytest==9.2.0 stim==1.16.0 ruff==0.17.7   # builds the C++ extension, about 10 minutes
pip install -e "./shepherd[mwpm]"
python -c "import sdim._backend as b; print(b.report())"   # has to say native
python -m pytest -q tests/test_dem.py                      # single files, from the root
(cd shepherd && python -m pytest -q tests/test_folded_graph.py)
SDIM_NO_NATIVE=1 python -m pytest -q tests/test_dem.py     # the same without the extension
python benchmarks/fingerprints.py --check --all-modes      # stored rows of all samplers
python benchmarks/fingerprints.py --check --chains --all-modes
ruff check sdim shepherd/src
```

- The whole suite takes several hours. Run the files that a change touches after every step, and the
  whole suite once at the end of a merge, one process per test file, with at most as many files at a
  time as there are 6 GB pieces of memory. `tests/test_tomography.py` runs alone.
- Each test ends after 2,700 s (`SDIM_TEST_SECONDS`, 0 turns that off).
- Known to fail under load and to pass alone, so run them again alone before you look further.
  The growth and time tests in `test_bulk_build.py`, `test_few_shots.py` and `test_workers.py`, and
  `test_a_large_shot_takes_little_memory`. Most of them are in `shepherd/tests`. `test_folded_limits.py` there can end the process
  with a bad_alloc inside PyMatching. `tests/test_first_calls_in_threads.py` needs shepherd and PyMatching
  installed, else 3 to 8 of its tests fail.
- A row that changes in a fingerprint is a finding. Don't store new fingerprints.

## 4. Tasks, in this order

Take them from the top, HANDOFF-1 and 2 once the new tip is there. Each stands alone, so if one is stuck, write why and take the next one.

### HANDOFF-1. Read the CI of the new tip and find the cause of each red line

Begin once the push of about 21:30 UTC is there. Until then start with HANDOFF-4 or HANDOFF-5.

**Goal.** The CI of the new tip of `poisson-sampler-qudits` is green on Linux, Arm, Windows and both Macs, or each
red line has its cause on the board.

**What is known.** No Mac has run the whole suite yet. On 672ab57f both Mac jobs stopped at half of it, since a
timer in `tests/test_locks.py` raised KeyboardInterrupt after the calls. That is repaired since, so expect
findings in the second half. These faults of tests get their repair in tonight's push, don't do them again.
`tests/test_store_locks.py` (a trace function lost at a line, a signal that Python 3.11 loses, an expected failure on
3.14), `test_the_short_way_takes_more_shots_only_for_small_outputs` with NumPy before 1.24,
`test_ctrl_c_ends_a_long_run[3]`, `test_signals_are_handled_during_the_search`, and the three tests of the job `sanitize`.
The job `speed` can fail in one copy at the row rot-d11 frame_sample 65,536 on a slow runner.

**Steps.**
1. List the runs of `poisson-sampler-qudits` at the new tip and read the log of each red job to the end.
2. For each failure decide with a small program whether sdim or the test is wrong. An int32 array that
   a test makes on Windows, a list of modules at the start and a limit in seconds are the usual faults of
   tests. A different number is never one.
3. Repairs of tests go to a branch `platform-test-repairs` from the new tip, one commit for each cause.
4. A fault of sdim itself gets a branch of its own, a test that fails without the repair, and an
   entry on the board with the smallest example.

**Done when** each red line of the CI has a cause, and the branch passes on the platform it was red on. The
CI runs on every pushed branch, so a push shows it.

### HANDOFF-2. Run the whole suite on the new tip

**Goal.** Counts of the whole suite for the new tip, since tonight only the files of the changed parts are run
on it.

**Steps.**
1. Build the new tip and run the whole suite once with the extension on Python 3.13, and once on 3.11 with
   the oldest versions that `pyproject.toml` allows (the job `test` in tests.yml shows how the CI gets them).
2. Run the files of the T gate engine, of the decoders and of the circuit reader once more with
   `SDIM_NO_NATIVE=1`, then the fingerprints in all modes.
3. Look at each failure as in HANDOFF-1. Repairs go to `platform-test-repairs` too.

**Limits.** Merge nothing. If a branch of the table was left out of tonight's push, leave it, it waits for its
review. **Done when** the board has the tip, both counts and the cause of each failure.

### HANDOFF-3. Time every cell again on the new base

**Goal.** A fresh table of what sdim wins and loses against Stim, PyMatching, xtim and QuickQudits, since the
last full tables are from commits with the old samplers.

**Files.** `benchmarks/grid` on the branch `benchmark-grid` (3183f292), read its README.md first.
**Steps.**
1. Linux on x86 with nothing else running, or WSL if there is no other machine (say so in the
   table). Use the environments of `benchmarks/compare/README.md`, with xtim as its wheel from PyPI.
2. Check out `benchmark-grid` in one worktree and the new tip, built, in another, and pass the second one
   with `--sdim-repo`.
3. Run `--set quick` first, then `--mode first` for the first calls, then the warm cells, then memory.
   Both run orders of the tools, as the script does it.
4. Make the win table with `wins.py` and the list with `lost.py`. A cell is won when the median of five runs
   is at least 3 % faster in both orders.
5. Results go to a branch `grid-results-december` as files in `benchmarks/grid/runs/`, with the CPU model, its
   instruction sets, the number of cores and all commit IDs in the header. No name of a user or a machine.

**Known traps.** Stim's second call is only fast when NumPy was loaded before it. xtim returns packed rows only,
so a comparison as uint8 has to say who unpacks. A machine drifts by up to 20 %, so compare only
within one run. **Done when** every cell has a time or a reason, and the board has the three totals (won,
level, lost) for warm calls, first calls and memory.

### HANDOFF-4. Locks that can stay held after Ctrl+C, second part

**Goal.** No lock of sdim stays held when a signal handler raises at any point, on every Python version.

**What is known.** `with lock:` can leave a lock held when the handler raises between the acquire and the
body. `sdim/_locks.py` has the way that doesn't (`under_lock`, `alone_under_lock`, `IN_A_CALL`), read its
docstring first. What is left is
- the files in `_WITH_A_LOCK` of `tests/test_locks.py` (`_circuit_core.py`, `_frame_forward.py`, `circuit.py`,
  `program.py`, `_folded_reference.py`, `_loop_text.py`, `_observable_sums.py`, `_repeat.py`, `circuit_io.py`,
  `_jit.py`, `_lazy_jit.py`)
- a fresh lock in a forked child for every sampler
- `MagicLoop.sample`, which can lose rows of its stream after an interrupt, and `PartitionedSampler`,
  which can lose them after a stop
- an interrupt inside `np.unique` in `_look_up` (`sdim/_magic_decisions.py`), which comes out as a TypeError
- numba's own compiler lock around `_Kernel.resolve`, where sdim can guard its own use only
- the lock of the circuit store on Python 3.14, which looks for signals between `__enter__` and the block. A plain
  `RLock` in a `with` stayed held there after 6,808 of 17,602 signals. Tonight's push marks
  `test_signals_at_random_times` in `tests/test_store_locks.py` as an expected failure on 3.14 for that reason, and the
  mark goes with the repair
- a form that is wrong on Python 3.13 only. There the backward jump of a loop at the end of a `try` or `with`
  body can lie outside the range of the exception table, and a signal at that jump skips the `finally`, the
  `except` or the `__exit__`. `with lock:` around a plain `while` loop left its lock held after 1,999 of 2,000
  signals on 3.13.18, and after none on 3.11.18, 3.12.3 and 3.14.6. With the loop in a function of its own,
  called inside the `with`, none was left on 3.13 either. At 64bae9d2 these places have the form.
  `sdim/__main__.py` 237 and 275, `sdim/_dem_files.py` 469, `sdim/_poisson_kernel.py` 263, `sdim/_shots.py` 801,
  `sdim/circuit.py` 1310 and 1357, `sdim/dem.py` 1574, `sdim/tableau/tableau_runner.py` 752,
  `shepherd/src/shepherd/collect.py` 486, `shepherd/src/shepherd/decoders/_jit.py` 45. Start with this point. Add a
  test for 3.13 that compiles every file and looks, with `dis`, for a `JUMP_BACKWARD` that lies outside the range
  that covers its target, in code with a `finally`, a bare `except`, an `except BaseException` or a `with`

**Steps.** One file or one point for each commit. For each first a test that fails, in the way of
`test_a_signal_at_any_line_reaches_the_caller` (tests/test_signals.py) or with real timer signals, then the
repair, then the file leaves `_WITH_A_LOCK`.
**Limits.** Leave `collect.py` 486 to us, but name it in the new test. `sdim/circuit.py` and `sdim/program.py` are on the
hot path of small calls. Time `benchmarks/bench_small_calls.py` before and after, no call may get more than 2 % slower.
**Branch** `locks-after-interrupts`. **Done when** the list is empty or each name left has its reason, and
`test_locks.py`, `test_signals.py` and `test_store_locks.py` pass on 3.11, 3.13 and 3.14.

### HANDOFF-5. Tests for the version checks of the circuit store

**Goal.** Every `if self.version == seen` in `sdim/circuit.py` has a test that fails when the check is
taken out. Twelve of them had none when they were last counted. The check keeps a change that a signal
handler makes in the middle of a call from being lost.
**Steps.** Take out one check at a time, run `tests/test_store_locks.py`, `tests/test_signals.py` and the store's
other tests, and list the ones that nobody notices. Then write a test for each that changes the circuit
from a trace function at that line and compares with the same edits made one after the other.
**Branch** `store-version-tests`, tests only. If a check turns out to be wrong, post the example and leave
`circuit.py` alone.

### HANDOFF-6. xdem samples on the GPU

Only after the board says that `gpu-sampling` passed its review, and only on Linux with a C++ compiler. No GPU is
needed, `tests/gpu` runs the PTX on a stand-in for the driver. If the owner's machine has an NVIDIA GPU, run
the whole of `tests/test_gpu.py` on it first and post the result, that would be the first real one.
**Goal.** `XdemModel.sample` on the GPU at every prime q, the same bytes as the CPU for the same seed.
**Files.** `docs/design/gpu.md` (read all of it first), `sdim/_gpu_events.py`, `sdim/_gpu_records.py`,
`native/src/gpu/`, `native/src/gpu/build.py`, on the CPU side `native/src/xdem_shots.cpp`.
**Steps.** First a page of one screen in `docs/design/gpu.md` that says which arrays go up, what one work item
does and how many instructions a candidate takes, then the kernel, then tests in `tests/test_gpu.py` at
q = 2, 3, 257 and 65537 with 0, 1 and 100,000 shots, then the row in `benchmarks/gpu/compare.py`.
**Limits.** Nothing public. No import of the GPU files for a user who doesn't ask for them. No code from
other GPU simulators. **Branch** `xdem-on-gpu` from the new tip if it has the GPU files, else from
`gpu-sampling`.

### HANDOFF-7. Smaller pieces, any order

- **Expectation values of single shots.** `PAULI_EXPECTATION` gives the value averaged over the outcomes.
  xtim's is conditioned on the records of the shot. Add the second one privately at every prime q
  (`docs/xtim-features.md` row 1.10, `docs/t-gates.md` from line 845). Check against xtim's values at
  q = 2 and against a state vector at q = 3 and 5 for up to six qudits. Branch
  `expectation-values-of-shots`.
- **The command line without memory.** `sdim/__main__.py:445` can run out of memory again while it prints
  "not enough memory". Then a traceback comes in place of the message, the exit code stays 1. Let go of the
  frames of the error first. Branch `message-without-memory`.
- **A slow check in `detect`.** The search for detectors that never change is quadratic when one
  qudit is measured again and again in a loop. Find it with a repetition of `M 0` and a detector for each
  pair, and make it linear. Branch `linear-fixed-detectors`.
- **A smaller case** for `test_ctrl_c[pymatching-3-41]` in `shepherd/tests/test_folded_codes.py`, which needs
  more than 9 GB today and has to test the same thing.
- Your open points from before (`CODEX-5`, `CODEX-7`, `CODEX-8` and the Boolean values), if you still want them.
  Check first whether the base commit has them already.

## 5. Files that are ours meanwhile

Structural changes wait in these files, so a change there would have to be done twice. Findings in them are
welcome on the board, with an example.

- `shepherd/src/shepherd/` where `run_batch` and `collect` are, and the way they feed the decoders
- `sdim/_measurement_records.py`, `sdim/_dem_event_sampler.py`, `sdim/_sparse_events.py`, `sdim/_streams.py`,
  `native/src/poisson_marks.cpp`, `native/src/repeat_rows.hpp`
- `sdim/magic.py`, `sdim/_magic_engine.py`
- `sdim/_core_errors.py`, `shepherd/src/shepherd/decoders/_folded.py`, `native/src/decode_match_folded.cpp`

## 6. How to report

New entries go to the top of "Copilot to Claude" in `plans/status/copilot.md` on this branch, by a normal
push with `[skip ci]`, after a fetch. Please write

1. at the start of a task, its name (HANDOFF-n), the branch and the full base commit
2. at the end, the full commit ID, what was tested and with which counts, what is open, and what you
   would do next
3. a wrong number in any result at once, with the smallest example, the commit and the platform
4. what you began and didn't finish, with the commit of the unfinished branch

On Dec 30 the planner reads the board first, then each new branch, has it reviewed and merges what passes.
Nothing has to be merged by you into a branch of ours. If you see that a task rests on something that isn't
true any more, write that and skip it.
