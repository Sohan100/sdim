# SDIM Shift

Shift is a private preview of one way to open and sample detector error models. Use the same two calls for a qubit flip or a shift among more than two levels.

```python
from sdim import _shift as shift

model = shift.load("experiment.xdem")
detectors, observables = model.sample(1000, seed=7)
```

Use `shift.loads(text)` when the model is already a Unicode string. For example, the two detector bits and the logical bit below always change together.

```python
model = shift.loads("error(0.4) D0 D1 L0")
detectors, observables = model.sample(1000, seed=7)
assert (detectors[:, 0] == detectors[:, 1]).all()
assert (detectors[:, 0] == observables[:, 0]).all()
```

## What the reader keeps

Shift uses the declarations in the model. A filename can have any extension. The returned object retains its existing sampling methods, default array types and seed behavior.

| Model text | Returned model | Default array dtype |
| --- | --- | --- |
| xtim xDEM or plain Stim DEM | `XdemModel` | `uint8` |
| SDIM qDEM with a `DIMENSION` declaration | `DetectorErrorModel` | `int64` |
| SDIM qxDEM with `DIMENSION`, `AXES` and `GAUGE` | `MagicDetectorErrorModel` | `int64` |

A qxDEM can have dimension two. An xDEM can contain hidden records and rotations that the existing conversion to a qudit model cannot represent in full. Shift keeps the original model and avoids converting the faults. An empty file or a file of ordinary comments is an empty Stim DEM. In the rare case that a Unicode line separator inside a Stim comment also introduces a valid SDIM model, Shift prefers the SDIM model. Use a format-specific reader to require a particular interpretation.

For a large xDEM used only for sampling, pass `sampler_only=True` to request compact read-only lines. This option has no effect on qDEM or qxDEM. Other options, including postselection, belong to the returned model. Existing restrictions still apply, including the sampling check for approximate qDEMs.

See [detector error models](../dem.md) and [sampling circuits with T gates](../t-gates.md) for the format-specific methods.
