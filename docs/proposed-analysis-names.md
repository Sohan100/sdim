# Proposed names for the analysis features

None of this is public yet. The code is in modules whose names start with an underscore, and
`sdim/__init__.py` does not export it. This page proposes the public names. The examples import from
the private modules, so they run today.

In all of it q is the prime qudit dimension, and records count the measurements M and M_X from 0, or
from the end when negative. A composite q is refused with a `ValueError` by everything here except
`inverse`, `approx_equals` of circuits and the diagrams without regions.

## Paulis

`sdim.Pauli(factors=None, dimension=2, phase=0)`, a product of Weyl operators on numbered qudits.

- `factors` is text such as `"X0*Z2^2"`, or `{qudit: (x, z)}`. Text may start with `w^k*` at any q,
  or with `-` at q = 2.
- The value is $\omega^{\mathrm{phase}} \prod_j W(x_j, z_j)$ with $W(x, z) = \omega^{xz/2} X^x Z^z$ and
  $\omega = e^{2 \pi i / q}$. At q = 2, $W(1, 1) = Y$, so `"X0*Z0"` reads back as `Y0` with its phase.
- Attributes: `dimension`, `factors` (`{qudit: (x, z)}`), `phase`.

```python
from sdim._pauli import Pauli

assert str(Pauli("X0*Z2^2", 3)) == "X0*Z2^2"
assert Pauli({0: (1, 0), 2: (0, 2)}, 3) == Pauli("X0*Z2^2", 3)
```

## Shortest logical errors

`DetectorErrorModel.shortest_graphlike_error(max_size=None)` and
`DetectorErrorModel.shortest_error(max_size, *, max_detectors=None, max_degree=None,
no_degree_increase=False, max_states=10_000_000)`, with the same two methods on `Circuit`.

Both return an `ErrorSet` (a list of `ModelError`) or `None`. A `ModelError` has `mechanism`,
`coefficients`, `detectors`, `observables`, `probability` and `source`, and prints as one line.

**Size.** An error is something the circuit can do, that is one mechanism applying one effect that it
lists with a probability above 0. A mechanism gives one outcome in a shot, so a set holds at most one
effect of each mechanism. The smallest size is then the fault distance of the model. A table channel
that lists X alone never applies $X^2$.

`shortest_graphlike_error` is the one search that counts two parts of one mechanism as two errors, as
Stim does, each part flipping at most two detectors. So its size can differ from that of
`shortest_error`.

`shortest_error` without `max_detectors` is exact and takes time exponential in `max_size`. With
`max_detectors` it is Stim's truncated search, which explores no partial set flipping more detectors
than that and can miss a set. At odd q its size is an upper bound only, however large `max_detectors`
is, since each step must cancel a detector with one listed effect, and `None` can mean only that no set
was found within the limits. The search without `max_detectors` is the way to be sure. The truncated
search raises `ValueError` after `max_states` partial sets (about 170 bytes each), so limits above 2 on a
large model end with an error. `max_degree` leaves out effects that flip more detectors
than it, and the limit is on the whole effect of a mechanism. `no_degree_increase` (only with
`max_detectors`) never adds an error that raises the number of flipped detectors. The `probability` of
a `ModelError` is that of its whole mechanism, not of the one effect.

`shortest_graphlike_error` is a shortest path search and fast, except where it must search over sets:
at odd q with loops of errors whose ratios do not cancel, or with a table that lists a Pauli without
all its multiples. There it can take time exponential in the size. Without `max_size` it first checks
by linear algebra that a logical set can exist at all.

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

- `targets`: `"D3"`, `"L0"`, `"D"`, `"L"` or a list of these. All of them by default. An unknown name
  raises.
- `ticks`: the TICK numbers wanted. All by default. A number that no TICK has, -1 included, is ignored.
- A TICK where a region is the identity is left out of the mapping.
- A target that is not deterministic raises. With `ignore_anticommutation_errors` the part of its
  region that anticommutes with a measurement, a reset or the start is dropped instead.
- Returns a read-only mapping `{"D0": {tick: Pauli}}` that builds each Pauli when it is read.

An error $X^x Z^z$ at a TICK where the region holds $(a, b)$ shifts the target by
$bx - az \bmod q$.

```python
from sdim import Circuit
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
`Z0 -> Z0`. Text is also read as Stim writes it. `Z0 -> rec[0]` has the identity as output, `1` is
the identity, `xor` may stand between records, `_X` is a dense Pauli, and `-rec[0]` is a minus sign
at q = 2 and the coefficient -1 at odd q.

`solve_flow_measurements` gives None for a flow that no records make hold. Where the circuit has
detectors the records are not unique, and it returns one choice.

```python
from sdim import Circuit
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
from sdim import Circuit
from sdim._diagrams import circuit_svg, circuit_text, matchgraph_svg, matchgraph_text

circuit = Circuit(2, 3)
circuit.add_gate("H", 0)
circuit.add_gate("CNOT", 0, 1)
assert circuit_text(circuit) == "q0: -H-@-\n       |\nq1: ---+-"
assert circuit_svg(circuit).startswith("<svg")
assert matchgraph_text(circuit) == ""
assert matchgraph_svg(circuit).startswith("<svg")
```

## Samplers without a model

`sdim._born_decisions.DrawnSampler`, proposed as `sdim.magic.StateDecisionSampler`. `compile_sampler_from_carried_state` and
`PartitionedSampler.sampler_for_pattern` return it in place of a `DecisionSampler` when the circuit has no `DecisionModel` and a
state vector draws the shots. It has `sample(shots, input_frame=None)`, `num_detectors`, `num_observables` and
`num_decisions`. Users see the name only as the type of the result.

## Speed against Stim

Measured at q = 2 on four cores of a 2.1 GHz Xeon against Stim 1.16, rotated surface code with
`after_clifford_depolarization` and `before_measure_flip_probability` 0.001 and d rounds, or the
repetition code, median of three or five runs. `benchmarks/bench_analysis.py` prints the flow, region,
diagram and unitary rows.

| what | case | Stim (ms) | sdim (ms) |
|---|---|---|---|
| graphlike search | surface d = 11 | 330 | 23 |
| graphlike search | surface d = 21 | 8100 | 250 |
| truncated search, limit 4 | surface d = 7 | 89000 | 17000 |
| truncated search, limit 2 | surface d = 11 | 380 | 250 |
| truncated search, limits 2 and 2 | surface d = 21 | 8600 | 400 |
| `explain_errors`, the 190,173 errors Stim explains | surface d = 21 | 1070 | 4200 |
| `explain_errors`, default (the 50,628 errors of the model's generators) | surface d = 21 | | 3000 |
| `has_all_flows` on all generators | surface d = 21 | 24 | 21 |
| `has_flow`, unsigned | surface d = 21 | 0.6 | 1.4 |
| all region Paulis read | surface d = 11 | 27 | 39 |
| all region Paulis read | surface d = 21 | 343 | 435 |
| circuit diagram, text | surface d = 21 | 30 | 91 |
| circuit diagram, SVG | surface d = 21 | 65 | 148 |
| `tableau_from_unitary` | 1 to 4 qubits | 0.02 to 0.19 | 0.13 to 0.56 |
| `unitary_from_tableau` | 1 and 2 qubits | 0.02 | 0.07 to 0.08 |

An earlier comparison of `explain_errors` with Stim compared different amounts of work, since the
sdim default explains fewer errors. The first of the two rows asks both for the same errors.

Truncated search with limits above 2, rotated surface code, `max_detectors` and `max_degree` as listed,
one run each. "Stops" means that 10,000,000 partial sets (1.7 GB) did not reach an answer.

| q | d | limits | sdim | Stim |
|---|---|---|---|---|
| 2 | 5 | 3, 3 | 0.20 s | 0.06 s |
| 2 | 5 | 4, 4 | 0.34 s | 0.73 s |
| 2 | 5 | 6, 4 | 1.3 s | |
| 2 | 7 | 3, 3 | 0.70 s | |
| 2 | 7 | 4, 4 | 19 s | |
| 2 | 11 | 3, 3 and above | stops (24 s) | |
| 3 | 5 | 3, 3 | 0.60 s | |
| 3 | 5 | 4, 4 | 7.7 s | |
| 3 | 7 | 3, 3 | 12 s | |
| 3 | 11 | 3, 3 and above | stops (28 to 33 s) | |
| 5 | 5 | 3, 3 | 5.1 s | |
| 5 | 5 | 4, 4 and above | stops (21 to 43 s) | |
| 5 | 11 | 3, 3 | stops (33 s) | |

At d = 11 the graphlike search and limits of 2 still answer.

sdim is also slower for every repetition code case with flows, regions or diagrams, where both take
under 6 ms. A reviewer measured regions at d = 5 at 1.8 ms against 1.6 ms for Stim.
