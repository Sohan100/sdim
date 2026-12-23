# Proposed names for the analysis features

None of this is public yet. The code is in modules whose names start with an underscore, and
`sdim/__init__.py` does not export it. This page proposes the public names. The examples import from
the private modules, so they run today.

In all of it q is the prime qudit dimension, and records count the measurements M and M_X from 0, or
from the end when negative. Composite q is refused with a `ValueError` everywhere on this page except
in `inverse`, the diagrams and `approx_equals` of circuits.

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

## Determined measurements

`Circuit.count_determined_measurements(*, unknown_input=False) -> int`

This is the number of records that follow from earlier ones. The qudits start in $\lvert 0\rangle$
unless `unknown_input` is set. Stim 1.16 also counts an outcome that a later RESET throws away as
determined. The count here does not, which agrees with sampling.

```python
from sdim._determined import count_determined_measurements

circuit = Circuit(2, 3)
circuit.add_gate("M", [0, 1])
assert count_determined_measurements(circuit) == 2
assert count_determined_measurements(circuit, unknown_input=True) == 0
```

## Inverse

`Circuit.inverse() -> Circuit` for unitary gates and TICKs, at any q. It refuses measurements, resets,
noise and annotations.

```python
from sdim._inverse import inverse

circuit = Circuit(1, 3)
circuit.add_gate("H", 0)
circuit.add_gate("P", 0)
assert [op.name for op in inverse(circuit).operations] == ["P_INV", "H_INV"]
```

## Explaining errors

`Circuit.explain_errors(errors=None, *, one_location=False) -> list[ExplainedError]`

`errors` is a `DetectorErrorModel`, an `ErrorSet` or `None` for every generator of the circuit's own
model. An `ExplainedError` has `detectors`, `observables` and `locations`. A location has
`instruction`, `tick`, `source` (the name `ErrorMechanism.source` uses), `qudits`, `pauli`,
`invisible`, `record` and `probability`.

```python
from sdim._explain import explain_errors

circuit = Circuit(1, 3)
circuit.add_gate("N1", 0, prob=0.01, noise_channel="f")
circuit.add_gate("M", 0)
circuit.add_gate("DETECTOR", expr="rec[-1]")
assert explain_errors(circuit)[0].locations[0].instruction == 0
```

## Flip simulator

`sdim.FlipSimulator(*, batch_size, disable_stabilizer_randomization=False, num_qubits=0, seed=None,
dimension=2)`

The methods and their arguments are those of `stim.FlipSimulator`: `do`, `set_pauli_flip`,
`broadcast_pauli_errors`, `append_measurement_flips`, `get_measurement_flips`, `get_detector_flips`,
`get_observable_flips`, `peek_pauli_flips`, `clear`, `copy`, and the counts `num_qubits`,
`num_measurements`, `num_detectors`, `num_observables` and `batch_size`. Flips are bool at q = 2 and
int64 mod q otherwise. A Pauli is one of Stim's names or `(x, z)`.

```python
from sdim._flip_simulator import FlipSimulator

simulator = FlipSimulator(batch_size=8, dimension=3, num_qubits=1, seed=1,
                          disable_stabilizer_randomization=True)
simulator.set_pauli_flip((2, 0), qubit_index=0, instance_index=3)
circuit = Circuit(1, 3)
circuit.add_gate("M", 0)
simulator.do(circuit)
assert simulator.get_measurement_flips(record_index=0).tolist() == [0, 0, 0, 2, 0, 0, 0, 0]
```

## MaxSAT problems

`Circuit.shortest_error_sat_problem(*, format="WDIMACS") -> str` and
`Circuit.likeliest_error_sat_problem(*, quantization=100, format="WDIMACS") -> str`, with the same on
`DetectorErrorModel`.

Each running sum mod q has one variable per residue, so the clauses grow as $q^2$. Sizes of the
shortest-error file for the rotated surface code with depolarizing noise and d rounds are as follows.

| q | d = 3 | d = 5 |
|---|---|---|
| 2 | 0.06 MB, 2,853 clauses | 0.40 MB, 17,533 clauses |
| 3 | 0.15 MB, 6,844 clauses | 0.98 MB, 42,126 clauses |
| 5 | 0.44 MB, 20,070 clauses | 3.11 MB, 123,586 clauses |

The likeliest-error files are up to 17% larger. A model that would need more than 50 million clauses
is refused.

```python
from sdim._sat import shortest_error_sat_problem

circuit = Circuit(1, 3)
circuit.add_gate("N1", 0, prob=0.01, noise_channel="f")
circuit.add_gate("M", 0)
circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
assert "p wcnf" in shortest_error_sat_problem(circuit)
```

## Time reversal

`Circuit.time_reversed_for_flows(flows=(), *, dont_turn_measurements_into_resets=False) ->
(Circuit, list[Flow])`

It keeps the detectors, the observables and the given flows. As in Stim, signs are not computed. A
measurement in the X basis turns into a RESET and an H. A detector or observable that relies on the
circuit starting in $\lvert 0\rangle$ is refused, so add a RESET first.

```python
from sdim._time_reverse import time_reversed_for_flows

circuit = Circuit(1, 3)
circuit.add_gate("RESET", 0)
reverse, flows = time_reversed_for_flows(circuit, ["I -> Z0"])
assert [op.name for op in reverse.operations] == ["M"]
assert str(flows[0]) == "Z0 -> I + rec[0]"
```

## Comparing and rounding

`Circuit.approx_equals(other, *, atol)`, `DetectorErrorModel.approx_equals(other, *, atol)` and
`DetectorErrorModel.rounded(digits)`.

```python
from sdim._approx import approx_equals

a, b = Circuit(1, 3), Circuit(1, 3)
a.add_gate("N1", 0, prob=0.01)
b.add_gate("N1", 0, prob=0.011)
assert approx_equals(a, b, atol=0.01) and not approx_equals(a, b, atol=1e-6)
```

## Where sdim is slower than Stim

The timings for the current code are still to be measured. `benchmarks/bench_analysis.py` prints them
and marks each case where sdim is slower than Stim at q = 2.
