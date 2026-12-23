# Proposed names for the analysis features

None of this is public yet. The code is in modules whose names start with an underscore, and
`sdim/__init__.py` does not export it. This page proposes the public names. The examples import from
the private modules, so they run today.

In all of it q is the prime qudit dimension, and records count the measurements M and M_X from 0, or
from the end when negative.

## Paulis

`sdim.Pauli(factors=None, dimension=2, phase=0)`, a product of Weyl operators on numbered qudits.

- `factors` is text such as `"X0*Z2^2"`, or `{qudit: (x, z)}`. Text may start with `-` at q = 2 or
  `w^k*` at odd q.
- Attributes: `dimension`, `factors` (`{qudit: (x, z)}`), `phase`.

```python
from sdim._pauli import Pauli

assert str(Pauli("X0*Z2^2", 3)) == "X0*Z2^2"
assert Pauli({0: (1, 0), 2: (0, 2)}, 3) == Pauli("X0*Z2^2", 3)
```

## Shortest logical errors

`DetectorErrorModel.shortest_graphlike_error(max_size=None)` and
`DetectorErrorModel.shortest_error(max_size, *, max_detectors=None, max_degree=None,
no_degree_increase=False)`, with the same two methods on `Circuit`.

Both return an `ErrorSet` (a list of `ModelError`) or `None`. A `ModelError` has `mechanism`,
`coefficients`, `detectors`, `observables`, `probability` and `source`, and prints as one line.

**Size.** One error is one mechanism applying one nonzero effect. $E$ and $E^k$ for $k \neq 0$ cost
the same, so X and X^2 each count once. In the graphlike search an error flips at most two detectors,
and two such errors from one mechanism count as two, as in Stim.

`shortest_error` without `max_detectors` is exact and takes time exponential in `max_size`. With
`max_detectors` it is Stim's truncated search, which can miss a set.

```python
from sdim import Circuit
from sdim._error_search import shortest_graphlike_error

circuit = Circuit(2, 3)
circuit.add_gate("N1", [0, 1], prob=0.01, noise_channel="f")
circuit.add_gate("M", [0, 1])
circuit.add_gate("DETECTOR", expr="rec[-2] - rec[-1]")
circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
assert len(shortest_graphlike_error(circuit)) == 2
```

## Detecting regions

`Circuit.detecting_regions(targets=None, ticks=None, *, ignore_anticommutation_errors=False)`

- `targets`: `"D3"`, `"L0"`, `"D"`, `"L"` or a list of these. All of them by default.
- `ticks`: the TICK numbers wanted. All by default.
- Returns a read-only mapping `{"D0": {tick: Pauli}}` that builds each Pauli when it is read.

An error $X^x Z^z$ at a TICK where the region holds $(a, b)$ shifts the target by
$bx - az \bmod q$.

```python
from sdim._regions import detecting_regions

circuit = Circuit(1, 3)
circuit.add_gate("TICK")
circuit.add_gate("M", 0)
circuit.add_gate("DETECTOR", expr="rec[-1]")
assert str(detecting_regions(circuit)["D0"][0]) == "Z0"
```

## Flows

`sdim.Flow(text=None, dimension=2, *, input=None, output=None, records=None)` and, on `Circuit`:

- `has_flow(flow, *, unsigned=False) -> bool`
- `has_all_flows(flows, *, unsigned=False) -> bool`
- `flow_generators() -> list[Flow]`
- `solve_flow_measurements(flows) -> list[dict | None]`, each dict `{record: coefficient}`

**Sign.** `"A -> B + c*rec[k]"` says that the value of A before the circuit equals the value of B
after it plus $\sum c_k \, \mathrm{rec}_k \bmod q$. So one M has the flows `Z0 -> I + rec[0]` and
`Z0 -> Z0`.

```python
from sdim._flows import Flow, has_flow

circuit = Circuit(1, 3)
circuit.add_gate("M", 0)
assert has_flow(circuit, Flow("Z0 -> I + rec[0]", 3))
assert has_flow(circuit, Flow("Z0 -> Z0", 3))
```

## Tableaus and unitaries

- `sdim.CliffordTableau(x_images, z_images)`, two lists of `Pauli`.
- `sdim.tableau_from_unitary(matrix, dimension=2, *, atol=1e-6) -> CliffordTableau`, which raises
  `ValueError` for a matrix that is not a Clifford unitary.
- `sdim.unitary_from_tableau(tableau) -> numpy.ndarray`, up to $2^{14}$ rows.

Qudit 0 is the most significant digit of a row number (Stim's `endian="big"`). The global phase is
fixed by making the first nonzero entry of the first column real and positive.

```python
import numpy as np
from sdim._clifford_unitary import tableau_from_unitary, unitary_from_tableau

w = np.exp(2j * np.pi / 3)
hadamard = np.array([[w ** (i * j) for j in range(3)] for i in range(3)]) / np.sqrt(3)
tableau = tableau_from_unitary(hadamard, 3)
assert str(tableau.x_images[0]) == "Z0"
assert np.allclose(unitary_from_tableau(tableau), hadamard)
```

## Diagrams

`Circuit.diagram(kind="text", *, targets=None, ignore_anticommutation_errors=False) -> str` with
`kind` `"text"` or `"svg"`, and
`DetectorErrorModel.diagram(kind="text", *, coordinates=None) -> str` for the matching graph, also on
`Circuit` as `kind="matchgraph-text"` and `"matchgraph-svg"`. `targets` draws detecting regions on the
TICKs. Today these are the four functions below.

```python
from sdim._diagrams import circuit_svg, circuit_text, matchgraph_svg, matchgraph_text

circuit = Circuit(2, 3)
circuit.add_gate("H", 0)
circuit.add_gate("CNOT", 0, 1)
assert circuit_text(circuit) == "q0: -H-@-\n       |\nq1: ---+-"
assert circuit_svg(circuit).startswith("<svg")
assert matchgraph_text(circuit) == ""
assert matchgraph_svg(circuit).startswith("<svg")
```

## Where sdim is slower than Stim

Measured at q = 2 on four cores of a 2.1 GHz Xeon, median of three runs, rotated surface code and
repetition code with rounds equal to d.

| what | case | Stim (s) | sdim (s) |
|---|---|---|---|
| all region Paulis read | surface d = 21 | 0.37 | 0.72 |
| `has_all_flows` on all generators | surface d = 21 | 0.023 | 0.083 |
| `has_flow`, unsigned | surface d = 21 | 0.0006 | 0.0024 |
| `tableau_from_unitary` | 1 to 4 qubits | under 0.0003 | under 0.0013 |
| `unitary_from_tableau` | 1 and 2 qubits | 0.00003 | 0.00016 |
| circuit diagram, text | surface d = 11 | 0.005 | 0.12 |
| circuit diagram, text | surface d = 21 | 0.027 | 1.51 |
| circuit diagram, SVG | surface d = 21 | 0.060 | 0.39 |
| matching graph, SVG | surface d = 21 | 0.56 | 0.63 |

The diagrams are written in Python and Stim's in C++. The shortest error searches and the detecting
region computation were as fast as Stim or faster in every case measured.
