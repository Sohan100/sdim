"""
Time slices of a circuit: the operations of each TICK drawn on the qudits at their coordinates.

The operations between two TICKs make one panel.  Where a qudit is used more than once between
them, the panel is split into as many layers as that takes, so no two gates are drawn on each other.
The 3D timeline and the step by step page are built from the same layers.
"""

from __future__ import annotations

import math
from typing import NamedTuple
from xml.sax.saxutils import escape

from ._diagrams import _PAIRS, _SHORT, _pauli_text
from .circuit import Circuit
from .gatedata import feedback_label, parse_pauli_product

_ANNOTATIONS = ("DETECTOR", "LOGICAL_OBSERVABLE", "LOGICAL_OBSERVABLE_PART", "OUTPUT_QUBITS", "DECISION",
                "I_ERROR", "II_ERROR")
_NOISE = ("N1", "N2", "I_ERROR", "II_ERROR")
_PAULI_POWERS = {"X": (1, 0), "X_INV": (-1, 0), "Z": (0, 1), "Z_INV": (0, -1)}


class _Glyph(NamedTuple):
    """One operation of a layer: its qudits, the label at each, and its family (see _FAMILIES)."""
    name: str
    qudits: tuple
    labels: tuple
    family: str
    index: int          # in circuit.operations


class _Layer(NamedTuple):
    tick: int           # the number of TICKs before it
    part: int           # 1 to parts, the layers of one tick
    parts: int
    glyphs: list


# The fill of a box of each family.
_FAMILIES = {"clifford": "#ffffff", "pauli": "#d7f0d0", "measure": "#444444", "reset": "#d9d9d9",
             "noise": "#f6b3b3", "magic": "#e4d2f5", "control": "#000000", "feedback": "#ffe9a8"}


def without_noise(circuit: Circuit) -> Circuit:
    """
    A copy of the circuit without N1, N2, I_ERROR and II_ERROR, for any diagram.

    Args:
        circuit (Circuit): Any circuit.

    Returns:
        Circuit: The copy.  The records keep their numbers.
    """
    made = Circuit(circuit.num_qudits, circuit.dimension, None, circuit.gate_data)
    made.operations.extend(op for op in circuit.operations if op.name not in _NOISE)
    return made


def _noise_label(name: str, params, q: int) -> str:
    table = params.get("pauli_probs")
    if table is not None and len(table) == 1:
        key = next(iter(table))
        words = []
        for x, z in zip(key[::2], key[1::2]):
            if "*" in (x, z):
                words.append("*".join(letter + "^*" for letter, e in (("X", x), ("Z", z)) if e == "*"))
            else:
                words.append(_pauli_text(x, z) if x or z else "I")
        return "E " + ",".join(words)
    if name == "N1" and table is None:
        kind = params.get("noise_channel", params.get("channel", "d"))
        if kind != "d":
            letter = "X" if kind == "f" else "Z"
            return f"E {letter}" if q == 2 else f"E {letter}^*"
        return "DEP"
    return "DEP2" if name == "N2" and table is None else name


def _glyph(circuit: Circuit, index: int, op) -> _Glyph:
    name, q = op.name, circuit.dimension
    params = op.params or {}
    if name == "CCZ":
        qudits = tuple(params["qudits"])
        return _Glyph(name, qudits, ("@",) * len(qudits), "magic", index)
    if name in ("TPP", "TPP_INV", "SPP", "SPP_INV"):
        product = parse_pauli_product(params["pauli"], q)
        short = ("T" if name[0] == "T" else "P") + ("'" if name.endswith("INV") else "")
        sign = "-" if product.negated else ""
        labels = tuple(f"{short}[{sign if i == 0 else ''}{_pauli_text(x, z)}]"
                       for i, (_, x, z) in enumerate(product.factors))
        return _Glyph(name, tuple(f[0] for f in product.factors), labels, "magic", index)
    qudits = (op.qudit_index,) if op.target_index is None else (op.qudit_index, op.target_index)
    if name == "FEEDBACK":
        x, z = feedback_label(params["pauli"], q)
        return _Glyph(name, qudits, (f"{_pauli_text(x, z)}^rec[{params['rec']}]",), "feedback", index)
    if name in _PAULI_POWERS:
        x, z = _PAULI_POWERS[name]
        return _Glyph(name, qudits, (_pauli_text(x % q, z % q),), "pauli", index)
    if name in ("N1", "N2"):
        return _Glyph(name, qudits, (_noise_label(name, params, q),) * len(qudits), "noise", index)
    if name == "MUL":
        label = f"MUL{int(params.get('a', params.get('scalar'))) % q}"
        return _Glyph(name, qudits, (label,), "clifford", index)
    if name == "SWEEP":
        return _Glyph(name, qudits, (f"{params['pauli']}^sweep[{params['index']}]",), "feedback", index)
    if name in _PAIRS:
        magic = name in ("CS", "CS_INV", "CH")
        return _Glyph(name, qudits, _PAIRS[name], "magic" if magic else "control", index)
    family = "measure" if name in ("M", "M_X") else "reset" if name == "RESET" else \
        "magic" if name in ("T", "T_INV") else "clifford"
    return _Glyph(name, qudits, (_SHORT.get(name, name),), family, index)


def _layers(circuit: Circuit, noise: bool = True) -> list:
    """The layers of a circuit, an empty tick giving none."""
    made, tick, front, group = [], 0, {}, []
    measured: list = []         # the layer of each record in this tick, -1 for an earlier tick

    def close():
        made.extend(_Layer(tick, part + 1, len(group), glyphs) for part, glyphs in enumerate(group))
        group.clear()
        front.clear()
        measured[:] = [-1] * len(measured)

    for index, op in enumerate(circuit.operations):
        if op.name == "TICK":
            close()
            tick += 1
            continue
        if op.name in _ANNOTATIONS or (not noise and op.name in _NOISE):
            continue
        glyph = _glyph(circuit, index, op)
        for qudit in glyph.qudits:
            if not 0 <= qudit < circuit.num_qudits:
                raise ValueError(f"Operation {index} acts on qudit {qudit}, which a circuit of "
                                 f"{circuit.num_qudits} qudits does not have.")
        at = max(front.get(qudit, 0) for qudit in glyph.qudits)
        if op.name == "FEEDBACK":
            # After the measurement that it reads.
            at = max(at, measured[op.params["rec"]] + 1)
        elif op.name in ("M", "M_X"):
            measured.append(at)
        for qudit in glyph.qudits:
            front[qudit] = at + 1
        while at >= len(group):
            group.append([])
        group[at].append(glyph)
    close()
    return made


def _positions(num_qudits: int, coordinates, used: set) -> list:
    """
    (x, y) of each qudit, the nearest two one apart.  With coordinates, the qudits of `used` without
    one go in a row below the others, and a qudit with neither is None and not drawn (Stim's
    numbering can leave gaps).  Without any coordinates, a square grid.
    """
    if not coordinates:
        side = math.isqrt(num_qudits - 1) + 1 if num_qudits else 0
        return [(float(i % side), float(i // side)) for i in range(num_qudits)]
    points, low, top, nearest = _frame(num_qudits, coordinates)
    bottom = max((p[1] for p in points.values()), default=0.0)
    others = [qudit for qudit in range(num_qudits) if qudit not in points and qudit in used]
    for i, qudit in enumerate(others):
        points[qudit] = (low + i * nearest, bottom + 2 * nearest)
    return [((points[i][0] - low) / nearest, (points[i][1] - top) / nearest) if i in points else None
            for i in range(num_qudits)]


def _frame(num_qudits: int, coordinates) -> tuple:
    """
    (points, low, top, nearest): the (x, y) of each qudit that has coordinates, the smallest x and y
    and the distance that becomes one.  `_positions` puts (x, y) at ((x - low) / nearest,
    (y - top) / nearest).
    """
    given = coordinates if hasattr(coordinates, "get") else dict(enumerate(coordinates))
    points = {qudit: _xy(c) for qudit in range(num_qudits) if (c := given.get(qudit)) is not None and len(c)}
    low = min((p[0] for p in points.values()), default=0.0)
    top = min((p[1] for p in points.values()), default=0.0)
    return points, low, top, _nearest(sorted(set(points.values())))


def _xy(c) -> tuple:
    return float(c[0]), float(c[1]) if len(c) > 1 else 0.0


def _used(layers: list) -> set:
    return {qudit for layer in layers for glyph in layer.glyphs for qudit in glyph.qudits}


def _nearest(points: list) -> float:
    """The smallest distance between two of these distinct points, sorted by x; 1 for fewer than two."""
    best = math.inf
    for i, (x, y) in enumerate(points):
        for a, b in points[i + 1:]:
            if a - x >= best:
                break
            best = min(best, math.hypot(a - x, b - y))
    return 1.0 if best == math.inf else best


def _box(x: float, y: float, label: str, family: str, title: str) -> str:
    half = max(11.0, 3.4 * len(label) + 4)
    fill = _FAMILIES[family]
    title = escape(title)
    if family == "control" and label == "@":
        return f'<g><title>{title}</title><circle cx="{x:g}" cy="{y:g}" r="5"/></g>'
    if family == "control" and label.startswith("+"):
        return (f'<g><title>{title}</title><circle cx="{x:g}" cy="{y:g}" r="10" fill="white" stroke="black"/>'
                f'<text x="{x:g}" y="{y + 4:g}">{escape(label)}</text></g>')
    ink = "white" if family == "measure" else "black"
    fill = "white" if family == "control" else fill
    return (f'<g><title>{title}</title><rect x="{x - half:g}" y="{y - 10:g}" width="{2 * half:g}" height="20" '
            f'rx="3" fill="{fill}" stroke="black"/><text x="{x:g}" y="{y + 4:g}" fill="{ink}">{escape(label)}</text>'
            f'</g>')


def _panel(layer: _Layer, at: list) -> str:
    """The gates of a layer, the qudits being at the pixel positions `at`."""
    lines, boxes = [], []
    for glyph in layer.glyphs:
        points = [at[qudit] for qudit in glyph.qudits]
        if len(points) == 2:
            (x1, y1), (x2, y2) = points
            # A slight bend keeps a long link clear of the qudits that it passes.
            length = math.hypot(x2 - x1, y2 - y1) or 1.0
            bend = 0.12 * length if length > 90 else 0.0
            mx = (x1 + x2) / 2 - bend * (y2 - y1) / length
            my = (y1 + y2) / 2 + bend * (x2 - x1) / length
            color = "#c0392b" if glyph.family == "noise" else "black"
            lines.append(f'<path d="M{x1:g} {y1:g}Q{mx:.1f} {my:.1f} {x2:g} {y2:g}" fill="none" stroke="{color}"/>')
        elif len(points) > 2:
            cx, cy = (sum(p[i] for p in points) / len(points) for i in (0, 1))
            lines.extend(f'<path d="M{cx:.1f} {cy:.1f}L{x:g} {y:g}" stroke="#7d3c98"/>' for x, y in points)
        title = f"{glyph.name} on {', '.join(f'q{v}' for v in glyph.qudits)} (operation {glyph.index})"
        for (x, y), label in zip(points, glyph.labels):
            boxes.append(_box(x, y, label, glyph.family, title))
    return "".join(lines) + "".join(boxes)


def timeslice_svg(circuit: Circuit, coordinates=None, *, ticks=None, noise: bool = True) -> str:
    """
    The time slices of a circuit as one SVG document, a panel for each layer.

    Args:
        circuit (Circuit): Any circuit.
        coordinates (mapping or sequence, optional): qudit -> (x, y, ...), such as the qubit_coords
            that sdim.stim_io.from_stim returns.  y grows downwards.  Without them the qudits go on a
            square grid.
        ticks (int or iterable of int, optional): The ticks to draw, tick k holding the operations
            after the k-th TICK.  Defaults to all.
        noise (bool): Draw N1 and N2.  Defaults to True.

    Returns:
        str: The SVG text.  Labels are Weyl operators, such as X^2, and each gate carries its name
            and qudits as a tooltip.

    Raises:
        ValueError: If an operation names a qudit that the circuit does not have.
    """
    layers = _layers(circuit, noise)
    used = _used(layers)
    if ticks is not None:
        chosen = {ticks} if isinstance(ticks, int) else set(ticks)
        layers = [layer for layer in layers if layer.tick in chosen]
    positions = _positions(circuit.num_qudits, coordinates, used)
    longest = max((len(label) for layer in layers for g in layer.glyphs for label in g.labels), default=1)
    spacing = max(48.0, 7.0 * longest + 14)
    margin = spacing / 2 + 4
    wide = max((p[0] for p in positions if p), default=0.0) * spacing + 2 * margin
    high = max((p[1] for p in positions if p), default=0.0) * spacing + 2 * margin + 16
    wide = max(wide, 130.0)
    columns = max(1, round(math.sqrt(len(layers) * high / wide))) if layers else 1
    rows = (len(layers) + columns - 1) // columns
    width, height = math.ceil(columns * wide), math.ceil(max(rows, 1) * high)
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="monospace" font-size="11" text-anchor="middle">',
            '<rect width="100%" height="100%" fill="white"/>']
    at = [p and (round(p[0] * spacing + margin, 1), round(p[1] * spacing + margin + 16, 1)) for p in positions]
    dots = "".join(f'<circle cx="{x:g}" cy="{y:g}" r="3" fill="#888"><title>q{i}</title></circle>'
                   f'<text x="{x:g}" y="{y + 20:g}" font-size="8" fill="#888">{i}</text>'
                   for i, (x, y) in ((i, p) for i, p in enumerate(at) if p))
    for k, layer in enumerate(layers):
        part = f" ({layer.part}/{layer.parts})" if layer.parts > 1 else ""
        body.append(f'<g transform="translate({(k % columns) * wide:g},{(k // columns) * high:g})">'
                    f'<rect x="2" y="2" width="{wide - 4:g}" height="{high - 4:g}" fill="none" stroke="#ccc"/>'
                    f'<text x="{wide / 2:g}" y="14" fill="#555">tick {layer.tick}{part}</text>'
                    f'{dots}{_panel(layer, at)}</g>')
    body.append("</svg>\n")
    return "\n".join(body)


def _page(title: str, body: str, style: str = "") -> str:
    """A whole HTML page that asks for nothing from anywhere."""
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">\n'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            "style-src 'unsafe-inline'; script-src 'unsafe-inline'\">\n"
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{escape(title)}</title>\n'
            f'<style>body{{margin:0;font-family:sans-serif}}{style}</style>\n</head><body>\n{body}\n</body></html>\n')


def timeslice_html(circuit: Circuit, coordinates=None, *, ticks=None, noise: bool = True) -> str:
    """
    `timeslice_svg` in an HTML page that scrolls, no wider than the window.  The arguments are the same.

    Returns:
        str: The HTML text.  It loads nothing from the network.
    """
    return _page("Time slices", timeslice_svg(circuit, coordinates, ticks=ticks, noise=noise),
                 "svg{max-width:100%;height:auto}")
