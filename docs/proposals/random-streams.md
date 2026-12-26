# New random streams as the default of 2.1

This is a plan. Nothing of it is switched on yet. In 2.1 the samplers give other random samples than 2.0 for the same seed, with the same exact law.

## Which engine runs

The columns are the number of shots of a call. The rows of a call never depend on that number, so a sampler may take another route for more shots.

| Call | 2.0, 1 / 64 / 1,024 / $2^{20}$ | 2.1 | Ready |
|---|---|---|---|
| `Program.sample_detectors`, `iter_detectors` | reference shot, then the frame simulator, all | noise events. 1 and 64 run forwards through the gates, 1,024 and $2^{20}$ use a table made backwards | yes |
| The same with `method="dem"` | fast walk of the error model, all | events of the error model, all | yes |
| `DetectorErrorModel.sample`, `compile_sampler`, `sample_sparse`, `sample_into`, also with `fast=True` | walk over the mechanisms, all | events of the error model, all | yes |
| The same with `return_fired` | the same walk | the same events and a second draw for the lists | written, not merged |
| `sample_with_fault_count` | a stream of its own | as in 2.0 | yes |
| `sample_measurements`, `iter_measurements` | reference shot, then the frame simulator, all | one value for each random outcome, and relations or forms for the other records | yes, on `pauli-strings-through-circuits` |
| `simulate(shots > 1)` | reference shot, then the frame simulator, all | the records of the row above, and detectors computed from them | yes |
| `simulate(1)`, `force_tableau`, `method="tableau"` | one tableau run for each shot | one key for a call and numbers from a counter | no |
| `method="phase_space"` | not in 2.0 | as it is | yes |
| T gate samplers, loops and circuits with feedback in `sdim.magic` | their own walk, all | as in 2.0 | yes |
| `sdim.attempts` | the walk of the error model | events of the error model | yes |
| `sdim.port`, decision samplers without T gates | the walk of the error model, with fired lists | events of the error model, with fired lists | no, they need the lists |
| `sdim.wide`, `sdim.dem_legacy` | Python code of their own | as in 2.0 | yes |
| shepherd's `collect` | samplers of the error model without a seed | the new ones | yes, no seeded output to change |

`simulate_frame` runs an array of operations against a reference shot that the caller gives. It takes one number from NumPy's global generator and stays as it is.

The following things decide, and nothing else does.

- The call and its arguments.
- The circuit. `Program` keeps the 2.0 sampler for initial tableaus that are not a computational basis state, at composite $q$, and for circuits whose relations are too long. The error model keeps it at composite $q$ too, where a plan of events would need numba, and for a probability below 0 or above 1.

The clock, the threads, the instruction set and the extension never decide. The limit on the relations counts terms, and the search takes the same steps with and without the extension.

## What goes in now

Seeded output changes once. So each part is in before the default changes, or it stays as it is for all of 2.x.

| Part | State | Proposal |
|---|---|---|
| Rate classes, block sizes and tiles of the error model events | done | in, and fixed from then on |
| Forward run for first shots on the circuit object | same rows as the present forward run | can come at any time |
| Relations and forms for records | done, both give the same rows | in |
| Fired lists on the events | rules in [noise-events.md](../design/noise-events.md), code not merged | in, once one shot is as fast as in 2.0 |
| `simulate` with several shots | done | in |
| Events for T gate circuits | an option that is not pushed, from 7.3 times faster to 3.6 times slower | open. They need a rule on the circuit alone that picks the winner. Without one before the release, these circuits keep the 2.0 stream |
| A counter based source for the noisy tableau shot | planned | in |
| Finer rate classes at $q > 2$ | not tried | not in |

The counter based source changes what a noisy tableau shot takes from NumPy's generator. In 2.0 the number of words depends on the noise, in one test 16 words for one shot and 140 for ten. With a counter a call takes one key.

## Promises between calls

We ran 2.0.2 and the new samplers with equal seeds at $q = 2$ and 3. Two promises of the 2.0 documentation broke with the switches.

1. `sample(n, return_fired=True)` has the rows of `sample(n)` in 2.0. With events it has other rows. The second draw repairs this, since it reads the events and never changes a row.
2. `sample_detectors(n)` has the values of `simulate(shots=n + 1)` in 2.0. `simulate` now takes the records of `sample_measurements` and computes its detectors from them, so this holds again. Two cases are left. A linear detector that is random without noise has uniform values in both calls, but not the same ones, since the two calls use other fills. And in a circuit that mixes very many qudits, or some twenty at a large q, the records keep the sampler of 2.0, so `sample_detectors` gives other shots than `simulate` ([measurement-records.md](../design/measurement-records.md)).

The following promises hold.

- The same calls in the same order after the same seed give the same rows.
- A compiled sampler has one stream. Its shots are the same however they are split over calls, so 1, 300 and 399 shots are the rows of one call for 700.
- Two samplers of an error model with one integer seed start at the same shot, so a call for more shots begins with the rows of a shorter one. The calls of `Program` now do this too, under equal seeds. In 2.0 they do not.
- `iter_detectors` has the rows of `sample_detectors`, for every `chunk_size` and `dtype`, packed or not.
- `sample_measurements` and `sample_detectors` under equal seeds see the same noise, so the detectors of the records are the detectors of the other call.

As in 2.0, one call of `Program` for 700 shots is not the same as two calls for 350, because each call draws its own seed.

One thing changes for good. The rows of `sample_measurements` are no longer shifts from `measurement_results`. That is still a possible shot without noise, and the difference of the two still satisfies every linear relation of the outcomes. So detectors computed from the difference are right.

## The global generators

- **NumPy.** The array calls take as much as in 2.0. The noisy tableau shots will take one key. We compared the generator with 2.0.2 after 11 kinds of calls at $q = 2$, 3 and 5, and it was the same after each. An array call takes one 64-bit number whatever the circuit is.
- **`random`.** This differs. In 2.0 the reference shot takes one or more words for each random outcome. The new samplers take one 64-bit number. So code that draws from `random` after such a call sees other numbers. To keep the old amount we would have to run the reference shot in every call, which is most of the time that the new samplers save. We accept this and write it in the changelog.

## Ranges of the seeding sequence

One key has $2^{64}$ words. With everything on they are used as follows.

| Words | Used by |
|---|---|
| 0 to $2^{62} - 1$ | T gate samplers, and the walk of 2.0 over the error model |
| $2^{62}$ to $2^{63} - 1$ | single tableau rows with a seed |
| $2^{63}$ on, $D = 0$ | events of the error model |
| $2^{63} + 2^{61}$ on, $D = 1$ | events and fills of the frame sampler |
| $2^{63} + 2^{62}$ on, $D = 2$ | fills of the records |
| $2^{63} + 3 \cdot 2^{61}$ on, $D = 3$ | fired lists |

[noise-events.md](../design/noise-events.md) names $D = 2$ for circuits with T gates. The records use it now. If T gate events come later, they get the words from $2^{62} + 2^{61}$ on, and the tableau rows keep the half below.

## The way back

There is no public setting and no environment variable. A switch inside sdim, read at each call, keeps the 2.0 engines for tests and for the comparison with the rows of 2.0.2. We delete no old code before the release, so a public setting is still a small change if somebody needs one. The changelog says that the samples for a given seed differ from 2.0, that their laws are the same, and that 2.0.2 gives the old samples.

None of `SDIM_DEM_EVENTS`, `SDIM_FRAME_EVENTS`, `SDIM_DEM_CHAIN`, `SDIM_FRAME_CHAIN` and `SDIM_RECORD_FILLS` is in 2.0.2 or on `main`. So we remove them without aliases.

## Where the new default is slower

`Program` against its present default on one core of a Xeon at 2.1 GHz with AVX-512, on rotated surface codes with d = 3, 5, 11 and 21, a repetition code with d = 9, and d = 5 and 11 at $q = 3$. Each number is new divided by old, the geometric mean and the range. Three rounds took both in turns.

| Call | Detectors | Records |
|---|---|---|
| New circuit, 1 shot | 0.07 (0.04 to 0.10) | 0.39 (0.18 to 0.93) |
| Again, 1 shot | 0.09 (0.05 to 0.36) | 0.06 (0.03 to 0.09) |
| Again, 64 shots | 0.13 (0.08 to 0.28) | 0.15 (0.09 to 0.22) |
| Again, 1,024 shots | 0.28 (0.20 to 0.70) | 0.23 (0.14 to 0.47) |
| Again, $2^{20}$ shots, packed or uint8, 5 circuits | 0.58 (0.45 to 0.77) | 0.56 (0.33 to 1.06) |

`sample` of the error model takes 0.37 of the time on average. The slower cells are the following.

| Cell | New / old | Proposal |
|---|---|---|
| Records of the repetition code d = 9, $2^{20}$ shots, packed | 1.06 | time it again, then accept |
| Detectors as int64, 65,536 shots and more, d = 5 and 11 | 1.04 to 1.11 on an older commit | time it again on the merged tree |
| First shot of a new error model sampler, d = 3 and 5, repetition d = 9, a device model as a list | 1.08 to 1.20 | accept, the circuit object is planned for first shots |
| Set-up of an error model with a `PauliTable` | 3 to 8 | accept, listed in the known limits |
| Set-up with 12,000 different probabilities | 1.04 to 1.46 | accept, listed in the known limits |
| Without the extension, first and single shots at $q > 2$ | 1.01 to 1.45 | accept |
| `return_fired`, one shot | 63 to 238 us against 7 to 43 us | has to come down before the default changes |

Small calls for records make the table of the noise in the fourth call, since it costs about what it saves in three. In a repetition code with 1,999 qudits this takes about 1 ms from the first two calls together at $q = 3$, and four or more small calls take about 1 ms more in all than with the table from the second call on.

Raw records must not take the events of the frame sampler alone. On the grid that was 4.5 times slower on average and up to 24 times. A circuit that has no relations goes back to the 2.0 sampler for this reason.

## Order of work

1. Fired lists on the events, in C++ and numba, with exact tests of their law.
2. `simulate` with several shots. This is done.
3. One internal switch for all of it, on the merged tree.
4. Rows of the 2.0.2 wheel at $q = 2$, 3, 5 and 2147483629 as stored results for the internal switch.
5. The whole grid, old against new. Then the default with its changelog entry. The docstring of `sample_detectors` and the changelog name the one case where `simulate` has other values, a linear detector that is random without noise. A user who needs equal values there computes the detectors from the records of `sample_measurements`, or calls `simulate`.
