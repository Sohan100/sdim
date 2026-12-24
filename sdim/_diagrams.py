"""
Diagrams of circuits, detecting regions and matching graphs, as text and SVG.

A circuit is drawn with one wire for each qudit and time to the right.  Instructions share a column
when their wires are free, and a TICK starts a new column.  Regions are drawn on the TICK columns,
as the Pauli on each wire.
"""

from __future__ import annotations

import copy
import re
from xml.sax.saxutils import escape

import numpy as np

from ._backend import compile_operations, instruction_fields, is_store
from ._lazy_jit import _kernel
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


# How an instruction is placed.
_SKIP, _ONE, _TWO, _TICK, _SPAN = 0, 1, 2, 3, 4
_REFERENCE = re.compile(r"rec\[\s*(-?\d+)\s*\]")
_KINDS = np.array([_SKIP if g in (0, 19, 20, 34, 35) else _TICK if g == 21 else
                   _SPAN if g in (27, 29, 30, 31, 32) else _TWO if g in (9, 10, 11, 12, 13, 18, 25, 26, 28) else _ONE
                   for g in range(36)], np.int64)


def _record_names(circuit: Circuit, operations, gate) -> dict:
    """{record: names of the detectors and observables that are complete at it}."""
    positions = np.flatnonzero((gate == 19) | (gate == 20))
    if not len(positions):
        return {}
    records = (gate == 14) | (gate == 15)
    total = int(np.count_nonzero(records))
    if is_store(operations):
        params = operations.params_at(positions)
    else:
        params = [operations[i].params for i in positions.tolist()]
    try:
        expressions = [str(entry["expr"]) for entry in params]
    except (KeyError, TypeError):
        return _record_names_from_terms(circuit)
    # Few expressions differ, so each is read once.
    number: dict = {}
    which = np.fromiter((number.setdefault(e, len(number)) for e in expressions), np.int64, len(expressions))
    spans = np.zeros((len(number), 4), np.int64)        # lowest and highest from the end, from the start
    for i, expression in enumerate(number):
        found = [int(r) for r in _REFERENCE.findall(expression)]
        if len(found) != expression.count("rec"):
            return _record_names_from_terms(circuit)
        back, ahead = [r for r in found if r < 0], [r for r in found if r >= 0]
        spans[i] = (min(back, default=0), max(back, default=-(1 << 60)), max(ahead, default=-1), len(found))
    low, high, ahead, count = spans[which].T
    seen = np.cumsum(records)[positions]
    if np.any(seen + low < 0) or np.any(ahead >= total):
        return _record_names_from_terms(circuit)
    record = np.maximum(seen + high, ahead)
    observable = gate[positions] == 20
    num_detectors = int(np.count_nonzero(~observable))
    target = np.where(observable, num_detectors + np.cumsum(observable) - 1, np.cumsum(~observable) - 1)
    keep = (count > 0) & (record >= 0)
    order = np.argsort(target[keep], kind="stable")
    names: dict = {}
    for t, r in zip(target[keep][order].tolist(), record[keep][order].tolist()):
        names.setdefault(r, []).append(f"D{t}" if t < num_detectors else f"L{t - num_detectors}")
    return names


def _record_names_from_terms(circuit: Circuit) -> dict:
    """`_record_names` for expressions that need evaluating."""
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
    return names


@_kernel
def _place(n, kind, a, b, first, second, extra_start, extra, column, cells, links, ticks):
    """
    Gives each instruction the first column in which its wires, and those between them, are free.
    Fills `column`, the (wire, column, label) rows of `cells`, the (column, lowest, highest wire)
    rows of `links` and the column of each TICK.  Returns their lengths and the number of columns.
    """
    free = np.zeros(n, np.int64)
    used, linked, ticked, width, base = 0, 0, 0, 0, 0
    for i in range(kind.shape[0]):
        k = kind[i]
        if k == 0:
            continue
        if k == 3:
            here = base
            for w in range(n):
                here = max(here, free[w])
            ticks[ticked] = here
            ticked += 1
            # Every wire is taken up to here.
            base = here + 1
            width = max(width, base)
            column[i] = here
            continue
        low, high = a[i], a[i]
        if k != 1:
            low, high = min(a[i], b[i]), max(a[i], b[i])
        here = base
        for w in range(low, high + 1):
            here = max(here, free[w])
        column[i] = here
        if k != 4:
            cells[used, 0], cells[used, 1], cells[used, 2] = a[i], here, first[i]
            used += 1
        if k == 2:
            cells[used, 0], cells[used, 1], cells[used, 2] = b[i], here, second[i]
            used += 1
        if high > low:
            links[linked, 0], links[linked, 1], links[linked, 2] = here, low, high
            linked += 1
        for w in range(low, high + 1):
            free[w] = here + 1
        for e in range(extra_start[i], extra_start[i + 1]):
            here += 1
            cells[used, 0], cells[used, 1], cells[used, 2] = a[i], here, extra[e]
            used += 1
            free[a[i]] = here + 1
        width = max(width, here + 1)
    return used, linked, ticked, width


def _layout(circuit: Circuit, targets, ignore_anticommutation_errors: bool) -> tuple:
    """
    (labels, cells, links, ticks, width, marks): `cells` has (wire, column, label number) rows,
    `links` (column, lowest wire, highest wire) rows, `ticks` the column of each TICK and `marks`
    {column: {wire: [(target, x, z)]}} of the chosen regions.
    """
    n = circuit.num_qudits
    operations = compile_operations(circuit)
    fields = instruction_fields(operations)
    if fields is not None:
        gate, a, b, no_a, no_b = fields
    else:
        if is_store(operations):
            operations = circuit.operations
        count = len(operations)
        gate = np.fromiter((op.gate_id for op in operations), np.int64, count)
        a = np.fromiter((0 if op.qudit_index is None else op.qudit_index for op in operations), np.int64, count)
        b = np.fromiter((0 if op.target_index is None else op.target_index for op in operations), np.int64, count)
    kind = _KINDS[gate]
    if n:
        a, b = a % n, b % n

    labels: list = []
    numbers: dict = {}

    def number(label: str) -> int:
        if label not in numbers:
            numbers[label] = len(labels)
            labels.append(label)
        return numbers[label]

    names = {g.gate_id: name for name, g in circuit.gate_data.gateMap.items()}
    first_of, second_of = np.zeros(36, np.int64), np.zeros(36, np.int64)
    for g in np.flatnonzero(np.bincount(gate, minlength=36)).tolist():
        name = names[g]
        pair = _PAIRS.get(name, (name, name)) if _KINDS[g] == _TWO else (_SHORT.get(name, name),) * 2
        if _KINDS[g] in (_ONE, _TWO) and g != 22:
            first_of[g], second_of[g] = number(pair[0]), number(pair[1])
    first, second = first_of[gate], second_of[gate]

    def params_of(positions) -> list:
        if is_store(operations):
            return operations.params_at(positions)
        return [operations[i].params for i in positions.tolist()]

    scaled = np.flatnonzero(gate == 22)
    if len(scaled):
        first[scaled] = [number(_label("MUL", params)) for params in params_of(scaled)]
    # CCZ and the gates about a Pauli product: the wires are in the params.
    spans = np.flatnonzero(kind == _SPAN)
    wires_of = []
    for i, params in zip(spans.tolist(), params_of(spans) if len(spans) else []):
        if "qudits" in params:
            wires = [w % n for w in params["qudits"]]
        else:
            wires = [w % n for w, _, _ in params["pauli"].factors]
        a[i], b[i] = min(wires), max(wires)
        wires_of.append(wires)

    # The names of the detectors follow the measurement that completes them.
    per_record = _record_names(circuit, operations, gate)
    extra_count = np.zeros(len(gate) + 1, np.int64)
    extra = []
    if per_record:
        at = np.flatnonzero((gate == 14) | (gate == 15))
        for record in sorted(per_record):
            extra_count[at[record] + 1] = len(per_record[record])
            extra += [number(name) for name in per_record[record]]
    extra_start = np.cumsum(extra_count)
    column = np.zeros(len(gate), np.int64)
    cells = np.zeros((2 * len(gate) + len(extra), 3), np.int64)
    links = np.zeros((len(gate), 3), np.int64)
    ticks = np.zeros(int(np.count_nonzero(gate == 21)), np.int64)
    used, linked, _, width = _place(n, kind, a, b, first, second, extra_start, np.array(extra, np.int64), column,
                                    cells, links, ticks)
    cells = cells[:used]
    if len(spans):
        more = [(wire, column[i], number(names[int(gate[i])]))
                for i, wires in zip(spans.tolist(), wires_of) for wire in wires]
        cells = np.concatenate((cells, np.array(more, np.int64)))
    ticks = ticks.tolist()
    marks: dict = {}
    if targets is not None:
        regions = detecting_regions(circuit, targets,
                                    ignore_anticommutation_errors=ignore_anticommutation_errors)
        for target in regions:
            for tick, pauli in regions[target].items():
                here = marks.setdefault(ticks[tick], {})
                for wire, (x, z) in pauli.factors.items():
                    here.setdefault(wire, []).append((target, x, z))
    return labels, cells, links[:linked], ticks, width, marks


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
    labels, cells, links, ticks, width, marks = _layout(circuit, targets, ignore_anticommutation_errors)
    n = circuit.num_qudits
    if not n:
        return ""
    one = len({t for wires in marks.values() for entries in wires.values() for t, _, _ in entries}) == 1
    if marks:
        more = []
        for column, wires in marks.items():
            for wire, entries in wires.items():
                # With one target the Paulis need no name.
                more.append((wire, column, len(labels)))
                labels.append(",".join(_pauli_text(x, z) + ("" if one else f"({t})") for t, x, z in entries))
        cells = np.concatenate((cells, np.array(more, np.int64)))

    lengths = np.array([len(label) for label in labels] + [0], np.int64)
    letters = np.zeros((len(labels) + 1, max(int(lengths.max()), 1)), np.uint8)
    for i, label in enumerate(labels):
        letters[i, :len(label)] = np.frombuffer(label.encode("ascii"), np.uint8)
    widths = np.ones(width, np.int64)
    np.maximum.at(widths, cells[:, 1], lengths[cells[:, 2]])
    # Column c starts at character starts[c], one character after the column before.
    prefix = len(f"q{n - 1}: ") + 1
    starts = prefix + np.concatenate(([0], np.cumsum(widths + 1)))
    total = int(starts[-1]) if width else prefix + 1
    canvas = _draw(2 * n - 1, total, starts, widths, cells, links, np.array(ticks, np.int64), letters, lengths)
    for wire in range(n):
        head = f"q{wire}: ".ljust(prefix - 1) + "-"
        canvas[2 * wire, :prefix] = np.frombuffer(head.encode("ascii"), np.uint8)
    text = canvas.tobytes().decode("ascii")
    lines = [text[i:i + total] for i in range(0, len(text), total)]
    lines[1::2] = [line.rstrip() for line in lines[1::2]]
    return "\n".join(lines)


@_kernel
def _draw(height, total, starts, widths, cells, links, ticks, letters, lengths):
    """The characters of the text diagram: a line for each wire and one between neighbors."""
    canvas = np.empty((height, total), np.uint8)
    for row in range(height):
        canvas[row] = 45 if row % 2 == 0 else 32          # "-" or " "
    for column in ticks:
        at = starts[column] + (widths[column] - 1) // 2
        for row in range(height):
            canvas[row, at] = 58                          # ":"
    for i in range(links.shape[0]):
        column, low, high = links[i, 0], links[i, 1], links[i, 2]
        at = starts[column] + (widths[column] - 1) // 2
        for row in range(2 * low + 1, 2 * high):
            canvas[row, at] = 124                         # "|"
    for i in range(cells.shape[0]):
        wire, column, label = cells[i, 0], cells[i, 1], cells[i, 2]
        length = lengths[label]
        at = starts[column] + (widths[column] - length) // 2
        for k in range(length):
            canvas[2 * wire, at + k] = letters[label, k]
    return canvas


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
        inner = (f'<rect x="{-half}" y="-10" width="{2 * half}" height="20" fill="white" stroke="black"/>'
                 f'<text y="4">{escape(label)}</text>')
    return name, f'<g id="{name}">{inner}</g>'


def circuit_svg(circuit: Circuit, targets=None, *, ignore_anticommutation_errors: bool = False) -> str:
    """
    The circuit as an SVG document.  The arguments are those of `circuit_text`.

    Returns:
        str: The SVG text.  Each region has its own color, and its Paulis carry the target as a
            tooltip.
    """
    labels, cells, links, ticks, width, marks = _layout(circuit, targets, ignore_anticommutation_errors)
    n = circuit.num_qudits
    longest = max((len(labels[i]) for i in np.unique(cells[:, 2]).tolist()), default=1)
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
    if len(links):
        xs = x_of(links[:, 0]).tolist()
        body.append("".join(map('<path d="M%d %dV%d" stroke="black"/>'.__mod__,
                                zip(xs, y_of(links[:, 1]).tolist(), y_of(links[:, 2]).tolist()))))
    definitions = []
    named = np.array([text[:1] in ("D", "L") and text[1:].isdigit() for text in labels], np.bool_)
    order = np.argsort(cells[:, 2], kind="stable")
    cells = cells[order]
    gates = cells[~named[cells[:, 2]]]
    present, begin = np.unique(gates[:, 2], return_index=True)
    for label, lo, hi in zip(present.tolist(), begin.tolist(), [*begin[1:].tolist(), len(gates)]):
        name, definition = _shape(labels[label])
        definitions.append(definition)
        points = zip(x_of(gates[lo:hi, 1]).tolist(), y_of(gates[lo:hi, 0]).tolist())
        body.append("".join(map(f'<use href="#{name}" x="%d" y="%d"/>'.__mod__, points)))
    # There are as many names of detectors and observables as targets, so they share their boxes.
    targets_at = cells[named[cells[:, 2]]]
    if len(targets_at):
        halves = [max(11, 7 * len(text) // 2 + 3) for text in labels]
        xs, ys = x_of(targets_at[:, 1]).tolist(), y_of(targets_at[:, 0]).tolist()
        body.append("".join(f'<use href="#t{halves[i]}" x="{x}" y="{y}"/><text x="{x}" y="{y + 4}">{labels[i]}</text>'
                            for i, x, y in zip(targets_at[:, 2].tolist(), xs, ys)))
        for half in sorted({halves[i] for i in targets_at[:, 2].tolist()}):
            definitions.append(f'<g id="t{half}"><rect x="{-half}" y="-10" width="{2 * half}" height="20" '
                               f'fill="#ffe9a8" stroke="black"/></g>')
    body.append("<defs>" + "".join(definitions) + "</defs>")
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
    # A table row of one power only (q > 2) is in no element of _graph_edges, which searches can scale.
    for i in np.flatnonzero(errors.fixed).tolist():
        detectors, observables = errors.flips(i)
        if 1 <= len(detectors) <= 2 and all(edge[:2] != (detectors, observables) for edge in edges):
            edges.append((detectors, observables, model.mechanisms[int(errors.mechanism[i])].probability))
    edges.sort(key=lambda edge: (sorted(edge[0].items()), sorted(edge[1].items())))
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
