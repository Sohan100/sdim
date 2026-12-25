"""
Time slices of a circuit: the operations of each TICK drawn on the qudits at their coordinates.

The operations between two TICKs make one panel.  Where a qudit is used more than once between
them, the panel is split into as many layers as that takes, so no two gates are drawn on each other.
The 3D timeline and the step by step page are built from the same layers.
"""

from __future__ import annotations

import math
import numbers
from bisect import bisect_left
from typing import NamedTuple
from xml.sax.saxutils import escape

from ._diagrams import _PAIRS, _SHORT, _pauli_text
from .circuit import Circuit
from .gatedata import feedback_label, parse_pauli_product

_ANNOTATIONS = ("DETECTOR", "LOGICAL_OBSERVABLE", "LOGICAL_OBSERVABLE_PART", "OUTPUT_QUBITS", "DECISION",
                "PAULI_EXPECTATION", "I_ERROR", "II_ERROR")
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
    dist = params.get("prob_dist")
    if name == "N2" and table is None and dist is not None:
        # The entries are in the order of the exponents (x1, z1, x2, z2), the identity first.
        chosen = [int(i) for i, value in enumerate(dist) if i and value > 0]
        if len(chosen) == 1:
            table = {tuple(chosen[0] // q ** k % q for k in (3, 2, 1, 0)): None}
        else:
            even = len(chosen) == q ** 4 - 1 and len({float(dist[i]) for i in chosen}) == 1
            return "DEP2" if even else "N2"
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


# The most that a layout may be wider than the smallest distance in it.
_SPREAD = 200


def _positions(num_qudits: int, coordinates, used: set) -> list:
    """
    (x, y) of each qudit, the nearest two at least one apart.  With coordinates, the qudits of `used`
    without one go in a row below the others, and a qudit with neither is None and not drawn (Stim's
    numbering can leave gaps).  Without any coordinates, a square grid.
    """
    if not coordinates:
        side = math.isqrt(num_qudits - 1) + 1 if num_qudits else 0
        return [(float(i % side), float(i // side)) for i in range(num_qudits)]
    points, place = _frame(num_qudits, coordinates)
    shifts = getattr(points, "shifts", {})
    placed = {}
    for qudit, c in points.items():
        x, y = place(*c[:2])
        dx, dy = shifts.get(qudit, (0, 0))
        placed[qudit] = (x + dx, y + dy)
    bottom = max((p[1] for p in placed.values()), default=0.0)
    others = [qudit for qudit in range(num_qudits) if qudit not in points and qudit in used]
    for i, qudit in enumerate(others):
        placed[qudit] = (float(i), bottom + 2)
    return [placed.get(i) for i in range(num_qudits)]


def _frame(num_qudits: int, coordinates) -> tuple:
    """
    (points, place): the (x, y, z) of each qudit that has coordinates, and the function that takes
    an (x, y) of theirs to where `_positions` draws it.

    Qudits at one (x, y) are set side by side in the order of z, and the whole layout is scaled up
    to make room.  Where the coordinates span more than _SPREAD times their smallest distance, the
    distances are dropped and only the order in x and in y is kept.
    """
    given = coordinates if hasattr(coordinates, "get") else dict(enumerate(coordinates))
    points = {qudit: _point(c, f"Qudit {qudit}") for qudit in range(num_qudits)
              if (c := given.get(qudit)) is not None and len(c)}
    groups: dict = {}
    for qudit, (x, y, z) in points.items():
        groups.setdefault((x, y), []).append((z, qudit))
    place = _scaled(sorted(groups))
    most = max(map(len, groups.values()), default=1)
    if most == 1:
        return points, place
    # A block of side ceil(sqrt(most)) at each place, with a gap as wide to the next one.
    side = math.isqrt(most - 1) + 1
    spread = 2 * side
    shifts = {}
    for key, members in groups.items():
        for i, (_, qudit) in enumerate(sorted(members)):
            shifts[qudit] = (i % side, i // side)

    def moved(x, y):
        a, b = place(x, y)
        return a * spread, b * spread

    return _Shifted(points, shifts), moved


class _Shifted(dict):
    """The points of the qudits, with the shift of each one that shares its (x, y)."""

    def __init__(self, points: dict, shifts: dict):
        super().__init__(points)
        self.shifts = shifts


def _point(c, what: str) -> tuple:
    values = [float(v) for v in c][:3]
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{what} has the coordinates {tuple(values)}, which are not finite.")
    return tuple(values + [0.0] * (3 - len(values)))


def _scaled(points: list):
    """
    The function that moves these distinct (x, y), sorted, to the origin with the nearest two one
    apart, or onto a grid by rank where that would be more than _SPREAD wide.
    """
    xs, ys = sorted({p[0] for p in points}), sorted({p[1] for p in points})
    low, top = (xs[0], ys[0]) if points else (0.0, 0.0)
    nearest = _nearest(points)
    if not points or max(xs[-1] - low, ys[-1] - top) / nearest <= _SPREAD:
        return lambda x, y: ((x - low) / nearest, (y - top) / nearest)
    return lambda x, y: (_rank(xs, x), _rank(ys, y))


def _rank(values: list, v: float) -> float:
    """The place of v among these sorted values, between two of them in proportion."""
    i = bisect_left(values, v)
    if i == len(values):
        return float(i - 1)
    if i == 0 or values[i] == v:
        return float(i)
    below, above = values[i - 1], values[i]
    return i - 1 + (v / 2 - below / 2) / (above / 2 - below / 2)


# The most things that a page draws, about what a browser still loads and turns.
_MOST_SVG, _MOST_3D = 150_000, 150_000


def _chosen(layers: list, ticks) -> list:
    if ticks is None:
        return layers
    chosen = {int(ticks)} if isinstance(ticks, numbers.Integral) else {int(t) for t in ticks}
    return [layer for layer in layers if layer.tick in chosen]


def _check_size(items: int, most: int, instead: str) -> None:
    if items > most:
        raise ValueError(f"This diagram would have {items} things to draw, more than {most}. {instead}")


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
        ValueError: If an operation names a qudit that the circuit does not have, a coordinate is
            not finite, or the picture would be too large to open (then choose `ticks`).
    """
    return _slices(circuit, coordinates, ticks, noise)[0]


def _slices(circuit: Circuit, coordinates, ticks, noise: bool) -> tuple:
    """(the SVG of `timeslice_svg`, its width, the width of one panel)."""
    layers = _layers(circuit, noise)
    used = _used(layers)
    layers = _chosen(layers, ticks)
    positions = _positions(circuit.num_qudits, coordinates, used)
    _check_size(len(layers) * sum(p is not None for p in positions)
                + sum(len(g.qudits) for layer in layers for g in layer.glyphs), _MOST_SVG,
                "Choose fewer with `ticks`, such as ticks=range(10).")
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
    return "\n".join(body), width, wide


def _page(title: str, body: str, style: str = "") -> str:
    """A whole HTML page that asks for nothing from anywhere."""
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">\n'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            "style-src 'unsafe-inline'; script-src 'unsafe-inline'\">\n"
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{escape(title)}</title>\n'
            f'<style>body{{margin:0;font-family:sans-serif}}{style}</style>\n</head><body>\n{body}\n</body></html>\n')


def timeslice_html(circuit: Circuit, coordinates=None, *, ticks=None, noise: bool = True) -> str:
    """
    `timeslice_svg` in an HTML page that scrolls.  The arguments are the same.

    A picture wider than the window is scaled down, but not so far that a panel is narrower than
    200 pixels.  Beyond that the page scrolls sideways.

    Returns:
        str: The HTML text.  It loads nothing from the network.
    """
    svg, width, wide = _slices(circuit, coordinates, ticks, noise)
    least = math.ceil(width * min(1.0, 200 / wide))
    return _page("Time slices", svg, f"svg{{max-width:100%;min-width:{least}px;height:auto}}")
