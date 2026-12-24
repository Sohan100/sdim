# Shot files, sweep values and tags

A proposal for the owner. It lists the names that are new on the branch `shot-file-options`. None of them is in
`sdim.__all__`. No existing name, default or output format changed. q is the qudit dimension.

## Commands

`python -m sdim` has four new verbs. They take Stim's option names. Without `--in` they read stdin, and without
`--out` they write stdout.

| verb | options |
|---|---|
| `sample` | `--in`, `--stim`, `--dimension`, `--shots` (default 1), `--seed`, `--out`, `--out_format` |
| `m2d` | `--circuit`, `--stim`, `--dimension`, `--in`, `--in_format`, `--sweep`, `--sweep_format`, `--out`, `--out_format`, `--obs_out`, `--obs_out_format`, `--append_observables`, `--skip_reference_sample`, `--ran_without_feedback` |
| `convert` | `--in`, `--in_format`, `--out`, `--out_format`, `--obs_out`, `--obs_out_format`, `--circuit`, `--stim`, `--types`, `--dem`, `--num_measurements`, `--num_detectors`, `--num_observables`, `--bits_per_shot`, `--dimension` |
| `sample_dem` | `--in`, `--shots` (default 1), `--seed`, `--out`, `--out_format`, `--obs_out`, `--obs_out_format`, `--err_out`, `--err_out_format`, `--replay_err_in`, `--replay_err_in_format` |

`detect` has the new options `--obs_out_format` and `--append_observables`, and `--out_format` also takes `hits`
and `ptb64`. `analyze_errors` has the new option `--keep_tags`.

Differences from Stim:

- `--in_format` is `01` when it is not given.
- `convert` writes the columns in the order M, D, L, whatever the order of the letters in `--types`.
- `sample` takes every sweep value as 0 and has no `--skip_reference_sample`.
- `detect` also writes `--obs_out` next to `--out_format dets`.
- `--keep_tags` is needed to keep tags in `analyze_errors`. Without it the output is what it was.

## Python names

| name | what it does | Stim's name |
|---|---|---|
| `compile_m2d_converter(..., ran_without_feedback=False)` | the records were taken without the Paulis that records control | the same |
| `M2DConverter.convert_file(...)` | converts file to file in blocks. It takes `ptb64`, which Stim's refuses | the same |
| `M2DConverter.num_sweep_bits`, `repr(converter)` | sweep values per shot | the same |
| `CompiledDemSampler.sample_write(...)` | writes detectors, observables and errors to files, or replays errors | the same |
| `Circuit.num_sweep_bits` | one more than the largest sweep index | the same |
| `CircuitInstruction.tag` | the tag of an instruction, `""` for none | the same |

`sdim._tags.TaggedModel` stays private. It has the new fields `detector_tags` and `observable_tags` and the new
methods `from_stim` and `to_stim` (q = 2).

## Sweep values and tags are on

`gatedata._SWEEP_VALUES` and `gatedata._TAGS` are now True. `add_gate` knows the gate `SWEEP`, `from_stim` reads
`sweep[k]` and tags, and `to_stim` writes them. At q > 2 a sweep value is a digit mod q.

One call that worked before now raises. `add_gate("H", 0, tag=3)` stored the number unread. A tag must be text now.

## Files

The formats are in [shot-files.md](../shot-files.md). A sweep file has one column per sweep value, and `dets`
names them `M0`, `M1`, ... as Stim does.

An error record has one column per generator of each mechanism, in the order of `dem.mechanisms`. Its value is
the coefficient that the shot applied, mod q. For a model read from Stim's text this is Stim's error bit. A
mechanism that flips nothing has a column that stays 0. Stim draws such an error.

`sample_dem` reads Stim's `.dem` text and sdim's own. It reads a Stim line with a probability above 1/2 as a
constant flip and a line that fires with the rest.
