# Circuits from Stim

## Observables of joined circuits

`from_stim` keeps the Stim index of each observable. When you join circuits with `+`, `+=`, `*` or `Program.append_circuit`, equal indices are one observable.

```python
from sdim import Program
from sdim.stim_io import from_stim

part = from_stim("X_ERROR(1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\nR 0")
detectors, observables = Program(part * 3).sample_detectors(1)
print(observables)      # sdim 2.0.2: [[1 1 1]], now: [[1]]
```

The three flips add up to 3, which is 1 mod 2.

A `LOGICAL_OBSERVABLE` that you add with `add_gate` has no index. It is always a new observable. The columns follow the order in which the observables were first written. So if `own` has one such observable, `part + own` has the Stim observable in column 0, and `own + part` has it in column 1.

If you need one column per copy, as before, give each copy its own index in the Stim text:

```python
parts = [from_stim(f"X_ERROR(1) 0\nM 0\nOBSERVABLE_INCLUDE({k}) rec[-1]\nR 0") for k in range(3)]
print(Program(parts[0] + parts[1] + parts[2]).sample_detectors(1)[1])       # [[1 1 1]]
```

`.chp` files and pickles from sdim 2.0.2 or before have no Stim index. Their observables still count one by one, so read the Stim text again before you join them.
