"""
Diagrams of circuits, detecting regions and matching graphs, as text and SVG.

A circuit is drawn with one wire for each qudit and time to the right.  Instructions share a column
when their wires are free, and a TICK starts a new column.  Regions are drawn on the TICK columns,
as the Pauli on each wire.
"""

from __future__ import annotations

import copy
from xml.sax.saxutils import escape

from ._error_search import _Errors, _graph_edges
from ._regions import _record_terms, detecting_regions
from .circuit import Circuit
from .dem import DetectorErrorModel

__all__ = ["circuit_text", "circuit_svg", "matchgraph_text", "matchgraph_svg"]

_SHORT = {"X_INV": "X'", "Z_INV": "Z'", "H_INV": "H'", "P_INV": "P'", "M_X": "MX", "RESET": "R",
          "T_INV": "T'"}
# (label of the first qudit, label of the second)
_PAIRS = {"CNOT": ("@", "+"), "CNOT_INV": ("@", "+'"), "CZ": ("@", "@"), "CZ_INV": ("@", "@'"),
          "SWAP": ("x", "x"), "CS": ("@", "S"), "CS_INV": ("@", "S'"), "CH": ("@", "H"), "N2": ("N2", "N2")}


def _label(name: str, params) -> str:
    if name == "MUL":
        return f"MUL{params.get('a', params.get('scalar'))}"
    return _SHORT.get(name, name)


def _cells(circuit: Circuit, names: dict) -> tuple:
    """
    Places every instruction.  Returns (cells, links, ticks, width): cells[(wire, column)] is a
    label, links lists (column, lowest wire, highest wire), ticks lists the column of each TICK.
    `names` maps a record to the detectors and observables that are complete at it.
    """
    n = circuit.num_qudits
    free = [0] * n
    cells: dict = {}
    links, ticks = [], []
    width = record = 0

    def place(wires: list, labels: list) -> int:
        nonlocal width
        low, high = min(wires), max(wires)
        column = max(free[low:high + 1])
        for wire, label in zip(wires, labels):
            cells[wire, column] = label
        if high > low:
            links.append((column, low, high))
        free[low:high + 1] = [column + 1] * (high + 1 - low)
        width = max(width, column + 1)
        return column

    for op in circuit.operations:
        name = op.name
        if name == "TICK":
            column = max(free)
            ticks.append(column)
            free[:] = [column + 1] * n
            width = max(width, column + 1)
            continue
        if name in ("I", "DETECTOR", "LOGICAL_OBSERVABLE", "OUTPUT_QUBITS", "DECISION"):
            continue
        params = op.params or {}
        if op.qudit_index is None:
            # CCZ and the gates about a Pauli product.
            if "qudits" in params:
                wires = [w % n for w in params["qudits"]]
            else:
                wires = [w % n for w, _, _ in params["pauli"].factors]
            place(wires, [name] * len(wires))
        elif op.target_index is None:
            wire = op.qudit_index % n
            place([wire], [_label(name, params)])
            if name in ("M", "M_X"):
                for target in names.get(record, ()):
                    place([wire], [target])
                record += 1
        else:
            first, second = _PAIRS.get(name, (name, name))
            place([op.qudit_index % n, op.target_index % n], [first, second])
    return cells, links, ticks, width


def _layout(circuit: Circuit, targets, ignore_anticommutation_errors: bool) -> tuple:
    """`_cells` and, per TICK column, {wire: [(target, x, z)]} of the chosen regions."""
    # The expressions say which records each one reads; the other gates do not matter to that.  Leaving
    # them out also lets a circuit with non-Clifford gates be drawn.
    bare = copy.copy(circuit)
    bare.operations = [op for op in circuit.operations
                       if op.name in ("M", "M_X", "DETECTOR", "LOGICAL_OBSERVABLE")]
    terms, num_detectors, _ = _record_terms(bare)
    last: dict = {}
    for record, entries in terms.items():
        for target, _ in entries:
            last[target] = max(record, last.get(target, 0))
    names: dict = {}
    for target, record in sorted(last.items()):
        label = f"D{target}" if target < num_detectors else f"L{target - num_detectors}"
        names.setdefault(record, []).append(label)
    cells, links, ticks, width = _cells(circuit, names)
    marks: dict = {}
    if targets is not None:
        regions = detecting_regions(circuit, targets,
                                    ignore_anticommutation_errors=ignore_anticommutation_errors)
        for target in regions:
            for tick, pauli in regions[target].items():
                column = marks.setdefault(ticks[tick], {})
                for wire, (x, z) in pauli.factors.items():
                    column.setdefault(wire, []).append((target, x, z))
    return cells, links, ticks, width, marks


def _pauli_text(x: int, z: int) -> str:
    def power(letter, e):
        return letter if e == 1 else f"{letter}^{e}"

    if x == z:
        return power("Y", x)
    return "*".join(power(letter, e) for letter, e in (("X", x), ("Z", z)) if e)


def circuit_text(circuit: Circuit, targets=None, *, ignore_anticommutation_errors: bool = False) -> str:
    """
    The circuit as text.

    Args:
        circuit (Circuit): Any circuit; `targets` needs a Clifford one of prime dimension.
        targets (str or list[str], optional): Detectors and observables whose regions to draw at
            the TICKs, as in `detecting_regions`.
        ignore_anticommutation_errors (bool): As in `detecting_regions`.

    Returns:
        str: One line per qudit, with links between them.  "@" is a control, "+" and "+'" the
            targets of CNOT and CNOT_INV, ":" a TICK, and D3 marks where detector 3 is complete.
    """
    cells, links, ticks, width, marks = _layout(circuit, targets, ignore_anticommutation_errors)
    n = circuit.num_qudits
    one = len({t for wires in marks.values() for entries in wires.values() for t, _, _ in entries}) == 1
    for column in ticks:
        for wire, entries in marks.get(column, {}).items():
            # With one target the Paulis need no name.
            cells[wire, column] = ",".join(_pauli_text(x, z) + ("" if one else f"({t})") for t, x, z in entries)
    widths = [1] * width
    for (_, column), label in cells.items():
        widths[column] = max(widths[column], len(label))
    # Column c starts at character starts[c] of its line, one character after the column before.
    starts = [0] * (width + 1)
    for column, w in enumerate(widths):
        starts[column + 1] = starts[column] + w + 1
    prefix = len(f"q{n - 1}: ")
    # Per line, {column: text}; only the occupied places, so the cost does not grow with their number.
    wires = [{column: ":" for column in ticks} for _ in range(n)]
    gaps = [dict(wires[0]) for _ in range(n - 1)] if n else []
    for (wire, column), label in cells.items():
        wires[wire][column] = label
    for column, low, high in links:
        for gap in range(low, high):
            gaps[gap][column] = "|"
        for wire in range(low + 1, high):
            if (wire, column) not in cells:
                wires[wire][column] = "|"

    def line(entries: dict, fill: str) -> str:
        parts, end = [], 0
        for column in sorted(entries):
            text, w = entries[column], widths[column]
            left = (w - len(text)) // 2
            parts.append(fill * (starts[column] + left - end))
            parts.append(text)
            end = starts[column] + left + len(text)
        parts.append(fill * (starts[width] - 1 - end))
        return "".join(parts)

    lines = []
    for wire in range(n):
        lines.append(f"q{wire}: ".ljust(prefix) + "-" + line(wires[wire], "-") + "-")
        if wire < n - 1:
            lines.append((" " * (prefix + 1) + line(gaps[wire], " ")).rstrip())
    return "\n".join(lines)


_COLORS = ("#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2")


def _svg(width: int, height: int, body: list) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="monospace" font-size="11" text-anchor="middle">\n'
            f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def _shape(label: str) -> tuple:
    """(id, definition) of the drawing of one gate label, centred on the origin."""
    name = "g" + "".join(c if c.isalnum() else f"_{ord(c)}" for c in label)
    if label == "@":
        inner = '<circle r="4"/>'
    elif label in ("+", "+'"):
        inner = f'<circle r="9" fill="white" stroke="black"/><text y="4">{escape(label)}</text>'
    else:
        half = max(11, 7 * len(label) // 2 + 3)
        fill = "#ffe9a8" if label[0] in "DL" and label[1:].isdigit() else "white"
        inner = (f'<rect x="{-half}" y="-10" width="{2 * half}" height="20" fill="{fill}" stroke="black"/>'
                 f'<text y="4">{escape(label)}</text>')
    return name, f'<g id="{name}">{inner}</g>'


def circuit_svg(circuit: Circuit, targets=None, *, ignore_anticommutation_errors: bool = False) -> str:
    """
    The circuit as an SVG document.  The arguments are those of `circuit_text`.

    Returns:
        str: The SVG text.  Each region has its own color, and its Paulis carry the target as a
            tooltip.
    """
    cells, links, ticks, width, marks = _layout(circuit, targets, ignore_anticommutation_errors)
    n = circuit.num_qudits
    longest = max((len(label) for label in cells.values()), default=1)
    step, row, left = max(34, 7 * longest + 10), 30, 50

    def x_of(column):
        return left + step * column + step // 2

    def y_of(wire):
        return 24 + row * wire

    total_width, height = left + step * width + 10, 24 + row * n
    body = []
    for wire in range(n):
        y = y_of(wire)
        body.append(f'<line x1="{left - 8}" y1="{y}" x2="{total_width - 5}" y2="{y}" stroke="#888"/>'
                    f'<text x="{left - 24}" y="{y + 4}">q{wire}</text>')
    for tick, column in enumerate(ticks):
        x = x_of(column)
        body.append(f'<line x1="{x}" y1="10" x2="{x}" y2="{height - 8}" stroke="#bbb" stroke-dasharray="3 3"/>'
                    f'<text x="{x}" y="9" fill="#888">{tick}</text>')
    for column, low, high in links:
        x = x_of(column)
        body.append(f'<line x1="{x}" y1="{y_of(low)}" x2="{x}" y2="{y_of(high)}" stroke="black"/>')
    shapes: dict = {}
    for (wire, column), label in cells.items():
        x, y = x_of(column), y_of(wire)
        shape = shapes.get(label)
        if shape is None:
            shape = shapes[label] = _shape(label)
        body.append(f'<use href="#{shape[0]}" x="{x}" y="{y}"/>')
    body.append("<defs>" + "".join(definition for _, definition in shapes.values()) + "</defs>")
    color: dict = {}
    for column, wires in sorted(marks.items()):
        for wire, entries in wires.items():
            for place, (target, a, b) in enumerate(entries):
                shade = color.setdefault(target, _COLORS[len(color) % len(_COLORS)])
                x, y = x_of(column), y_of(wire) + 10 * place
                text = _pauli_text(a, b)
                body.append(f'<g><title>{target} {text}</title>'
                            f'<rect x="{x - 4 * len(text) - 3}" y="{y - 8}" width="{8 * len(text) + 6}" '
                            f'height="16" rx="7" fill="{shade}" fill-opacity="0.85"/>'
                            f'<text x="{x}" y="{y + 4}" fill="white">{text}</text></g>')
    return _svg(total_width, height, body)


# ----------------------------------------------------------------- matching graphs


def _graph(model) -> tuple:
    """(model, [(detectors, observables, probability)]) of the errors that flip 1 or 2 detectors."""
    if not isinstance(model, DetectorErrorModel):
        model = DetectorErrorModel.from_circuit(model)
    errors = _Errors(model, max_degree=2)
    first, second = _graph_edges(errors)
    edges = []
    for i, j in zip(first.tolist(), second.tolist()):
        detectors, observables = errors.flips(i)
        if j >= 0:
            more, extra = errors.flips(j)
            detectors = {**detectors, **more}
            for k, v in extra.items():
                observables[k] = (observables.get(k, 0) + v) % errors.q
        observables = {k: v for k, v in observables.items() if v}
        edges.append((detectors, observables, model.mechanisms[int(errors.mechanism[i])].probability))
    edges.sort(key=lambda edge: (sorted(edge[0]), sorted(edge[1])))
    return model, edges


def matchgraph_text(model) -> str:
    """
    The matching graph of a model, one edge per line.

    Args:
        model (DetectorErrorModel or Circuit): A circuit is turned into its model first.

    Returns:
        str: Lines such as "D0:1 D1:2  L0:1  p=0.001": the value that the error adds to each
            detector and observable, and the probability of its mechanism as the model lists it.  An
            error with one detector is an edge to the boundary.
            Errors that flip more than two detectors are not in the graph.
    """
    _, edges = _graph(model)
    lines = []
    for detectors, observables, probability in edges:
        ends = [f"D{t}:{v}" for t, v in sorted(detectors.items())]
        ends += ["boundary"] * (2 - len(ends))
        flips = " ".join(f"L{k}:{v}" for k, v in sorted(observables.items()))
        lines.append(f"{' '.join(ends)}  {flips + '  ' if flips else ''}p={probability:g}")
    return "\n".join(lines)


def _positions(num_detectors: int, edges: list, coordinates) -> list:
    """(x, y) of each detector: from its coordinates, or in layers by distance from the boundary."""
    if coordinates is not None:
        points = []
        for t in range(num_detectors):
            c = list(coordinates[t]) + [0, 0]
            # A third coordinate (time) goes up and to the right.
            depth = c[2] if len(coordinates[t]) > 2 else 0
            points.append((c[0] + 0.45 * depth, c[1] - 0.6 * depth))
        return points
    near: list = [[] for _ in range(num_detectors)]
    layer = [None] * num_detectors
    queue = []
    for detectors, _, _ in edges:
        ends = list(detectors)
        if len(ends) == 2:
            near[ends[0]].append(ends[1])
            near[ends[1]].append(ends[0])
        elif layer[ends[0]] is None:
            layer[ends[0]] = 0
            queue.append(ends[0])
    for start in range(num_detectors + 1):
        for u in queue:
            for v in near[u]:
                if layer[v] is None:
                    layer[v] = layer[u] + 1
                    queue.append(v)
        rest = next((t for t in range(start, num_detectors) if layer[t] is None), None)
        if rest is None:
            break
        layer[rest] = 0
        queue = [rest]
    taken: dict = {}
    points = []
    for t in range(num_detectors):
        points.append((layer[t], taken.get(layer[t], 0)))
        taken[layer[t]] = points[-1][1] + 1
    return points


def matchgraph_svg(model, coordinates=None) -> str:
    """
    The matching graph of a model as an SVG document.

    Args:
        model (DetectorErrorModel or Circuit): A circuit is turned into its model first.
        coordinates (mapping or sequence, optional): The coordinates of each detector, as in
            Stim's DETECTOR (x, y, t).  Without them the detectors are laid out by their distance
            from the boundary.

    Returns:
        str: The SVG text.  Edges that flip an observable are red, edges to the boundary are short
            gray stubs.  Each edge carries its values as a tooltip.
    """
    model, edges = _graph(model)
    points = _positions(model.num_detectors, edges, coordinates)
    if not points:
        return _svg(10, 10, [])
    low_x, low_y = min(p[0] for p in points), min(p[1] for p in points)
    span = max(max(p[0] for p in points) - low_x, max(p[1] for p in points) - low_y, 1)
    scale = max(12.0, min(60.0, 900.0 / span))
    at = [(round(30 + (x - low_x) * scale, 1), round(30 + (y - low_y) * scale, 1)) for x, y in points]
    body = []
    for detectors, observables, probability in edges:
        ends = sorted(detectors)
        x1, y1 = at[ends[0]]
        x2, y2 = at[ends[1]] if len(ends) == 2 else (x1 - 14, y1 - 14)
        color = "#d62728" if observables else ("#555" if len(ends) == 2 else "#bbb")
        title = " ".join([f"D{t}:{detectors[t]}" for t in ends]
                         + [f"L{k}:{v}" for k, v in sorted(observables.items())])
        body.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}"><title>{title} '
                    f'p={probability:g}</title></line>')
    for t, (x, y) in enumerate(at):
        body.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#1f77b4"><title>D{t}</title></circle>'
                    f'<text x="{x}" y="{y - 7}" font-size="8">{t}</text>')
    width = int(max(x for x, _ in at)) + 30
    height = int(max(y for _, y in at)) + 30
    return _svg(width, height, body)
