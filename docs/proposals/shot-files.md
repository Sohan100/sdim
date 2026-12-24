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
| `CircuitInstruction.tag` | the tag of an instruction, `""` for none and when tags are off | the same |

`sdim._tags.TaggedModel` stays private. It has the new fields `detector_tags` and `observable_tags` and the new
methods `from_stim` and `to_stim` (q = 2).

## Sweep values and tags stay off in the library

`gatedata._SWEEP_VALUES` and `gatedata._TAGS` stay False. So `add_gate` has no gate `SWEEP`, `from_stim` refuses
`sweep[k]` and drops tags, and a `tag=` is what it was. `sample`, `m2d`, `convert` and `analyze_errors
--keep_tags` turn both on while they run, and `detect` leaves them off. Python code that needs sweep values or
tags sets the same two switches.

Turning them on for everyone is your decision. It makes `SWEEP`, `tag=` and more Stim text public. These inputs
would then raise, although they work today:

- `add_gate("H", 0, tag=3)`, which stores the number unread. A tag must be text.
- `from_stim` on a tag on `REPEAT`, since it unrolls the block.
- `from_stim` on two different tags in one `ELSE_CORRELATED_ERROR` chain, or on the lines of one observable,
  since each becomes one instruction.

## Internal reader of error models

`sdim._dem_files.read_model(text)` is not public. It reads Stim's `.dem` text at q = 2, with `repeat` blocks,
`shift_detectors`, `^`, coordinates and tags, and sdim's own text. `sample_dem` uses it.

## Files

The formats are in [shot-files.md](../shot-files.md). A sweep file has one column per sweep value, and `dets`
names them `M0`, `M1`, ... as Stim does.

An error record has one column per generator of each mechanism, in the order of `dem.mechanisms`. Its value is
the coefficient that the shot applied, mod q. For a model read from Stim's text this is Stim's error bit. The column
of an error that flips nothing holds whether it happened, as for any other error. The sampler never draws such an
error, so `sample_write` draws it from a separate stream, and the detectors of a seed stay the same.

`sample_dem` reads Stim's `.dem` text and sdim's own. It reads a Stim line with a probability above 1/2 as a
constant flip and a line that fires with the rest.
