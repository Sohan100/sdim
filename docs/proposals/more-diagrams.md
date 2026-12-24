# More diagrams

These calls exist in `sdim/_diagram_slices.py`, `sdim/_diagram_3d.py` and
`sdim/_diagram_stepper.py` and are not public. This page proposes the names to give them. All of
them work at every dimension q and label gates with Weyl operators at q > 2. Every HTML page is one
file that loads nothing from the network, with a viewer written in plain JavaScript.

`coordinates` is qudit -> (x, y), or for a matching graph detector -> (x, y, t), such as
`info.qubit_coords` and `info.detector_coords` from `from_stim(text, return_info=True)`.

The examples use this circuit.

```python
circuit = Circuit(2, 3)
circuit.add_gate("RESET", [0, 1])
circuit.add_gate("H", 0)
circuit.add_gate("CNOT", 0, 1)
circuit.add_gate("TICK")
circuit.add_gate("N1", 1, noise_channel="f", prob=0.01)
circuit.add_gate("M", [0, 1])
circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
```

Qudits at one (x, y) are drawn side by side in the order of their third coordinate. A picture with
more than 150,000 things (SVG and 3D pages) is refused, and `ticks` chooses a part of a circuit. The
glTF files have no limit.

## `sdim.timeslice_svg(circuit, coordinates=None, *, ticks=None, noise=True) -> str`

One panel for the gates of each TICK, laid out by the qudits' coordinates. A tick that uses a qudit
twice is split into several panels.

```python
open("slices.svg", "w").write(timeslice_svg(circuit, {0: (0, 0), 1: (1, 0)}))
```

## `sdim.timeslice_html(circuit, coordinates=None, *, ticks=None, noise=True) -> str`

The same SVG in an HTML page.

```python
open("slices.html", "w").write(timeslice_html(circuit, noise=False))
```

## `sdim.timeline_3d_gltf(circuit, coordinates=None, *, ticks=None, noise=True) -> str`

The circuit over time as a glTF 2.0 file, time going up.

```python
open("circuit.gltf", "w").write(timeline_3d_gltf(circuit))
```

## `sdim.timeline_3d_html(circuit, coordinates=None, *, ticks=None, noise=True) -> str`

The same scene in a page that turns, moves and zooms it.

```python
open("circuit.html", "w").write(timeline_3d_html(circuit))
```

## `sdim.matchgraph_3d_gltf(model, coordinates=None) -> str`

The matching graph of a circuit or a detector error model as a glTF file.

```python
open("graph.gltf", "w").write(matchgraph_3d_gltf(circuit, [(0, 0, 0)]))
```

## `sdim.matchgraph_3d_html(model, coordinates=None) -> str`

The same graph in a page.

```python
open("graph.html", "w").write(matchgraph_3d_html(circuit))
```

## `sdim.stepper_html(circuit, coordinates=None, *, noise=True, detector_coordinates=None) -> str`

A page that walks through a Clifford circuit layer by layer. The reader puts X^a Z^b on a qudit
and sees it go through the gates, with the records, detectors and observables that it shifts. It
is not an editor. The circuit cannot be changed in it. Given the coordinates of the qudits and of
the detectors, it rings the detectors that the errors shift at their places.

```python
open("steps.html", "w").write(stepper_html(circuit))
```

## `sdim.without_noise(circuit) -> Circuit`

The circuit without its noise, for the diagrams that have no `noise` argument.

```python
circuit_svg(without_noise(circuit))
```
