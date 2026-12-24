# Circuit utilities

The circuit calls exist in `sdim/_circuit_utilities.py` and are not public. This page proposes the names
to give them. All of them work at every qudit dimension q. Operation i is `circuit.operations[i]`,
with REPEAT blocks written out.

## `Circuit.depth(*, noise=False) -> int`

The number of layers when each qudit is used at most once per layer and every operation is placed
as early as it can be. `TICK` and the other annotations do not count. Noise counts with
`noise=True`. A Pauli controlled by a measurement record comes after its measurement.

```python
circuit = Circuit(3, 3)
circuit.add_gate("H", [0, 1])
circuit.add_gate("CNOT", 0, 1)
circuit.add_gate("M", [0, 1, 2])
circuit.depth()  # 3
```

## `Circuit.layers(*, noise=False) -> list[np.ndarray]`

The operation indices of each layer.

```python
circuit.layers()  # [array([0, 1, 5]), array([2]), array([3, 4])]
```

## `Circuit.is_unitary() -> bool`

Whether the circuit has no measurement, reset, noise, feedback or sweep value.

```python
circuit.is_unitary()  # False
```

## `Circuit.ops_array() -> OpsArrays(gate, qudit, target, scalar)`

One int64 entry per operation. `qudit` and `target` are -1 where there is none, and `scalar` is the
scalar of a `MUL`.

```python
circuit.ops_array().target  # array([-1, -1,  1, -1, -1, -1])
```

## `Circuit.pauli_arrays() -> PauliArrays`

The Pauli gates as `(gate_op, gate_qudit, gate_exponents)` with the exponents (x, z) of X^x Z^z,
and the noise as `(noise_op, noise_qudits, noise_channel, channels)`. A channel is a pair
`(exponents, probabilities)` with rows (x1, z1, x2, z2), where -1 stands for every nonzero exponent
in equal shares. That keeps a depolarizing channel at 3 or 15 rows at any q.

```python
noisy = Circuit(1, 5)
noisy.add_gate("X_INV", 0)
noisy.add_gate("N1", 0, noise_channel="f", prob=0.1)
arrays = noisy.pauli_arrays()
arrays.gate_exponents  # array([[4, 0]])
arrays.channels[0]     # (array([[-1,  0,  0,  0]]), array([0.1]))
```

## `Circuit.expand_to_generators(*, max_operations=10**7) -> Circuit`

The same unitary up to a global phase, written in `H`, `P`, `CNOT`, `I`, `X`, `X_INV`, `Z` and
`Z_INV`. Measurements, resets, noise and annotations stay. `T`, `CS`, `CCZ`, `CH` and `TPP` are
refused. Powers of `P` grow with q, so `P_INV` is q - 1 copies of `P` and the call refuses a result
above `max_operations`.

```python
circuit = Circuit(2, 3)
circuit.add_gate("CZ", 0, 1)
circuit.expand_to_generators()  # H H H 1, CNOT 0 1, H 1
```

## Qiskit, q = 2 only

These are in `sdim/_qiskit_interop.py`. Qiskit stays an optional import. Qudit k is qubit k, and
Qiskit writes qubit 0 rightmost in labels and lowest in statevector indices.

### `sdim.from_qiskit(value) -> Circuit | PauliString | CliffordTableau`

Takes a `QuantumCircuit`, `Pauli`, `PauliList` or `Clifford`. A circuit may hold Clifford gates,
Paulis, `measure`, `reset` and `barrier`. Every other instruction is refused by name.

```python
source = qiskit.QuantumCircuit(2, 1)
source.h(0)
source.cx(0, 1)
source.measure(1, 0)
from_qiskit(source)  # H 0, CNOT 0 1, M 1
```

### `sdim.to_qiskit(value) -> QuantumCircuit | Pauli | PauliList | Clifford`

Takes a `Circuit`, `PauliString` or `CliffordTableau`. Noise, non-Clifford gates, feedback and
annotations other than `TICK` are refused by name.

```python
to_qiskit(PauliString.from_text("-XZ_"))  # Pauli('-IZX')
```

### `sdim.to_qiskit_label(string) -> str`

The label of one Pauli string, without Qiskit.

```python
to_qiskit_label(PauliString.from_text("-XZ_"))  # '-IZX'
```

## Choices to confirm

- Depth leaves noise out unless asked.
- `TICK` is not a barrier for `depth` and `layers`.
- `to_qiskit` refuses `DETECTOR` and the other annotations instead of dropping them.
- `T` and the other non-Clifford gates are refused both ways, although Qiskit has them.
- `channels` uses -1 for a uniform nonzero exponent instead of listing q - 1 Paulis.
