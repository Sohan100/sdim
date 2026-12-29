# What the repeated-circuit comparison builds

The warm `loop_dem` case times **`DetectorErrorModel.from_circuit(from_stim(text))`**. SDIM reads a fresh circuit, expands its repeated operations and writes a flat detector error model. Text generation, interpreter startup and the initial imports are outside this timer. The grid discards each returned model within the measured loop.

The original grid recorded losses of 170.23× and 24.40× on these two cases. In the rerun on the [integrated tree](https://github.com/Sohan100/sdim/commit/d90d7e2d28d5c9696ecdf3d93a78ba25b0b1cb7b) the distance-3 circuit with 5,000 rounds took 179.33 times as long as Stim and distance 5 with 1,000 rounds took 23.53 times as long. **Both remain losses.** The separate timings below show how much depends on the representation returned to the caller.

[Both directions and all methods](tables.md) · [Repeat times](times.csv) · [Model sizes](sizes.csv)

## What remains folded

The baseline `7cc27865` private Shepherd call can leave 4,997 or 997 identical interior rounds as one repeated block. The table puts the archived Stim time for each circuit beside the two separate SDIM measurements. All times include parsing and are in milliseconds per warm call.

| Circuit | Shepherd folded | Shepherd then expand | Stim in the original grid |
|---|---:|---:|---:|
| rot-d3-r5000 | 0.060 | 47.65 | 0.814 |
| rot-d5-r1000 | 0.109 | 29.96 | 3.044 |

The [replay table](tables.md) gives both revisions with more precision. The grid reverses the tool order. The SDIM diagnostic reverses its own method order. The columns give context for the same inputs and do not establish a paired speedup. The private model represents the same errors compactly. The flat model contains 205,005 or 129,017 mechanisms. The combined timings measure each path end to end.

The private representation is an implementation of a standard DEM. It adds no public model family. The [Shepherd reader](https://github.com/Sohan100/sdim/blob/7cc2786520121e1f93e1bfab7aa5b87921217a70/shepherd/src/shepherd/decoders/_from_circuit.py) uses a held circuit core when eligible. Its `decoder_for_folded` can use a short graph or expand the model for a decoder that requires it. No decoder construction or decoding is timed here.

## Timing boundaries

| Method | Expression and retained input |
|---|---|
| Public flat model | The grid expression above, including parsing. |
| Read circuit | `from_stim(text)` only. The returned circuit can still be lazy. |
| Shepherd folded model | `_folded_model(from_stim(text))`, where the helper belongs to Shepherd. |
| Shepherd with circuit held | `_folded_model(circuit)` on an existing circuit. |
| Folded constructor | `FoldedErrorModel.from_circuit(from_stim(text))` with the general circuit reader. |
| Expand existing folded model | `folded.unroll()` with the private model already built. |
| Shepherd then expand | `_folded_model(from_stim(text)).unroll()` with fresh inputs. |
| Shepherd then line sections | `_folded_model(from_stim(text)).line_sections()` with fresh inputs. |

The first table in [the results](tables.md) reproduces the two archived comparisons directly. The separate SDIM experiment uses the same grid worker, input text and callable for the public method. It changes the surrounding work. Each revision ran on a separate core. Each circuit used one new interpreter per direction with all eight methods in that worker, then again in the opposite method order in the second worker. Each method uses the grid warm-up and calibration and five timed repeats. The worker releases the return reference within each timed iteration. The allocator can retain storage afterward. The number of calls per repeat is in `times.csv`. Its seconds columns already divide by that count. The two directions here reverse the eight methods. They do not time the competing tool again. Do not combine these times with previously recorded competitors to rescore the grid.

## Checks and limitations

After timing, the profiler observed `_shared_compile`, a store count and `_unfold_now` on the public path on both revisions. The integrated revision also ran `_read_locked`. The Shepherd reader left the circuit’s operation arrays deferred on both inputs. Both folded routes produced the ordered public columns after expansion. The comparison checked model dimensions, labels, sources and all seven column arrays on both circuits, and unchanged global Python and NumPy generator states. The timing release omits model contents.

The size table counts stored operation rows before and after expansion. The walk visits 246 or 758 noise gates. Its byte counter covers the folded walk and excludes the circuit and tables. The flat column size sums the seven numeric arrays. These measures omit other objects and allocator overhead. They use different representations and cannot be subtracted to infer process memory savings.

## Run details

- Original SDIM `7cc2786520121e1f93e1bfab7aa5b87921217a70`. Integrated SDIM `3def83e362389202f3b4f41a23c0149e8bb8426f`, public tree `f95619ee1125b01d49c772c0e88c15ad84f1354a`.
- Grid `3183f292114a6513f854a1379b9302ac9192cd43`. Linux x86-64, two AMD EPYC 7763 sockets, 64 cores each (128 physical, 256 logical). CPU features include SSE2, SSE4.2, AVX, AVX2 and BMI2. Native SDIM selected AVX2. The archived Stim 1.16.0 wheel reported SSE2. One pinned thread per worker, CPython 3.12.15, NumPy 2.5.5, seed 12345.
- Use Python 3.11 or newer with the adjacent grid and recheck results. The offline replay checks the four timing and size input files, all method and case keys, and the published tables. It cannot rerun the private model comparisons.

```sh
sha256sum -c SHA256SUMS
python -IB replay.py
```

Use `python -IB replay.py --write` to regenerate the tables.
