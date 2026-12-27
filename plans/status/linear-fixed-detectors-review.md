# Review of linear-fixed-detectors.patch

Base `7cc2786520121e1f93e1bfab7aa5b87921217a70`, patch SHA-256 573fb984. Reviewed on a local build with GCC 13.3, Python 3.13.18 and NumPy 2.5.5. The code is on no branch yet and nothing is merged.

**Verdict.** The patch is correct. No case was found where it changes a decision or an output. One thing should change before it goes in. It makes one kind of chain linear and leaves others quadratic. `linear-fixed-detectors-v2.patch` beside this file covers those too (SHA-256 95b08efd).

## What should change

HANDOFF-7 asks for linear time when a qudit is measured again and again. Two parts of the patch are narrower than that.

1. `measured_` remembers one qudit for the whole circuit. `M 0 1` in a round, or any gate on another qudit between two measurements, clears it, and the whole row is looked at again.
2. The short way in `merge` needs all new targets at or after the last one of the row. A detector that looks back two rounds, or two detectors on the same pair of records, have targets that interleave by one, and the whole row is copied again.

Milliseconds of `has_fixed_detectors` in the real extension, q = 3, 20,000 rounds, median of three runs in changing order

| Round | Base | Patch | v2 |
|---|---:|---:|---:|
| `M 0`, detector on the last two records | 295 | 1.1 | 1.2 |
| `M 0 1`, a detector for each qudit | 591 | 74 | 1.8 |
| `M 0`, detector that looks back two rounds | 294 | 312 | 0.7 |

With 200,000 rounds three of the five new timing tests take over 5 s with the patch. All five pass with v2.

## What v2 does

- `last_` keeps for each qudit whether the gate before in the walk was an `M` or an `M_X` of it. Only a gate on that qudit clears it.
- `merge` finds the end of the row that the new targets can touch, and merges only that part. This replaces the special case for a shared boundary.
- The order of the rows, from the last target to the first, is the one of the patch.
- The tests of the patch are all kept. New are 18 cases of rounds without a reset against `DetectorErrorModel`, and 5 cases with 200,000 rounds and a limit of 5 s.

## What was run

| Check | Patch | v2 |
|---|---|---|
| Probe of the archive, 1,171,875 merges and 7,326 circuits, ASan and UBSan | agrees | agrees |
| 18,000 more random circuits, 2 to 6 qudits, six dimensions, ASan and UBSan, 11,741 of them fixed | agrees | agrees |
| `tests/test_fixed_detectors.py`, `tests/test_cli.py` | 62 passed, 1 skipped | 85 passed, 1 skipped |
| Five other test files that use `detect` | 338 passed | 338 passed |
| `check/native_cli_fingerprint.py`, 36 cases | same as the base | same as the base |

The skipped test needs xtim. Ordinary memory circuits (surface code d = 3 to 21, repetition code d = 25 with 1,000 rounds) take the same time, within 7 % of the base.

Not run, the whole suite, builds without the extension (no Python file of the library changes), other compilers and platforms. A line in CHANGELOG.md is missing in both patches.
