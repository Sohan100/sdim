"""
3D diagrams: a circuit over time and a matching graph, as glTF and as an HTML page with a viewer.

Both are first a scene of line segments and boxes.  In glTF, y is up: a circuit's time goes up and
its qudits lie in the x, z plane at their coordinates.  The page draws the scene on a canvas with a
small viewer written here, so it needs no network and no library.
"""

from __future__ import annotations

import base64
import itertools
import json
import math
import struct

from ._diagram_slices import (_FAMILIES, _MOST_3D, _check_size, _chosen, _layers, _page, _point, _positions, _scaled,
                              _used)
from ._diagrams import _positions as _graph_positions
from ._error_search import _Errors, _graph_edges
from .circuit import Circuit
from .dem import DetectorErrorModel


class _Scene:
    """
    lines: (start, end, color) or (start, end, color, name); boxes: (centre, size, color, label, name).
    A point is (x, y, z) and a color "#rrggbb".  legend: (color, meaning) of what the scene holds.
    """

    def __init__(self):
        self.lines, self.boxes, self.legend, self.note = [], [], [], ""


# (family, color, meaning) as the timeline draws them.
_KINDS = (("clifford", "#f4f4f4", "gate"), ("control", "#000000", "control"), ("pauli", _FAMILIES["pauli"], "Pauli"),
          ("measure", _FAMILIES["measure"], "measurement"), ("reset", _FAMILIES["reset"], "reset"),
          ("noise", _FAMILIES["noise"], "noise"), ("magic", _FAMILIES["magic"], "non-Clifford or Pauli product"),
          ("feedback", _FAMILIES["feedback"], "controlled by a record"))


def _timeline_scene(circuit: Circuit, coordinates, noise: bool, ticks=None) -> _Scene:
    scene = _Scene()
    layers = _layers(circuit, noise)
    used = _used(layers)
    layers = _chosen(layers, ticks)
    at = _positions(circuit.num_qudits, coordinates, used)
    top = max(len(layers) - 0.5, 0.5)
    for qudit, (x, z) in ((i, p) for i, p in enumerate(at) if p):
        scene.lines.append(((x, -0.5, z), (x, top, z), "#999999"))
        scene.boxes.append(((x, -0.5, z), 0.06, "#999999", f"q{qudit}", f"q{qudit}"))
    for height, layer in enumerate(layers):
        for glyph in layer.glyphs:
            points = [(at[q][0], float(height), at[q][1]) for q in glyph.qudits]
            link = "#c0392b" if glyph.family == "noise" else "#000000"
            scene.lines.extend((points[0], other, link) for other in points[1:])
            where = f"tick {layer.tick}, {glyph.name} on {', '.join(f'q{v}' for v in glyph.qudits)}"
            for point, label in zip(points, glyph.labels):
                small = glyph.family == "control" and label == "@"
                size = 0.14 if small else 0.34
                color = _FAMILIES["control"] if small else \
                    "#f4f4f4" if glyph.family in ("control", "clifford") else _FAMILIES[glyph.family]
                scene.boxes.append((point, size, color, label, f"{label}: {where}"))
    found = {glyph.family for layer in layers for glyph in layer.glyphs}
    scene.legend = [(color, meaning) for family, color, meaning in _KINDS if family in found]
    scene.legend.append(("#999999", "qudit over time"))
    return scene


def _flips(generators: list, coefficients, q: int) -> tuple:
    """The sorted ((target, value), ...) of a sum of multiples of generators."""
    total: dict = {}
    for a, generator in zip(coefficients, generators):
        for target, value in generator.items():
            total[target] = (total.get(target, 0) + a * value) % q
    return tuple(sorted((t, v) for t, v in total.items() if v))


def _line(flips: tuple, q: int) -> tuple:
    """The flips up to a multiple: the first value made 1."""
    if not flips:
        return flips
    inverse = pow(flips[0][1], -1, q)
    return tuple((t, v * inverse % q) for t, v in flips)


def _rank(vectors: list, q: int) -> int:
    """The rank over F_q of sparse vectors {target: value}."""
    pivots: dict = {}
    for vector in vectors:
        vector = {t: v % q for t, v in vector.items() if v % q}
        while vector:
            t = min(vector)
            if t not in pivots:
                pivots[t] = vector
                break
            other = pivots[t]
            factor = vector[t] * pow(other[t], -1, q) % q
            for k, v in other.items():
                vector[k] = (vector.get(k, 0) - factor * v) % q
                if not vector[k]:
                    del vector[k]
    return len(pivots)


def _chance_edges(model: DetectorErrorModel) -> tuple:
    """
    ([(detectors, observables, chance)], large, only, partial): the edges of the matching graph, each with the
    chance that the model's errors flip exactly it with a nonzero power, and the numbers of errors
    that are not in the graph, with more than two detectors or with observables alone.  `partial` is
    True where there were too many to count them all.
    """
    errors = _Errors(model, max_degree=2)
    q, nd = errors.q, errors.num_detectors
    first, second = _graph_edges(errors)
    mechanisms = model.mechanisms
    # The errors of each mechanism up to a multiple, with the chance of each.
    large, only, chances, partial = set(), set(), {}, False

    def seen(line, chance):
        degree = sum(t < nd for t, _ in line)
        if degree > 2:
            large.add(line)
        elif line and not degree:
            only.add(line)
        elif line:
            chances.setdefault(line, []).append(chance)

    for mechanism in mechanisms:
        if not mechanism.probability:
            continue
        generators = [{int(t): int(v) for t, v in g.items()} for g in mechanism.generators]
        total: dict = {}
        if mechanism.table is not None:
            for row, p in zip(mechanism.table.coefficients.tolist(), mechanism.table.probabilities.tolist()):
                line = _line(_flips(generators, row, q), q)
                total[line] = total.get(line, 0.0) + p
        else:
            rank = _rank(generators, q)
            if q ** len(generators) <= 4096:
                lines = {_line(_flips(generators, [n // q ** k % q for k in range(len(generators))], q), q)
                         for n in range(1, q ** len(generators))}
            else:
                # Too many to list: the generators and their sum, so the errors left out are at least these.
                partial = True
                lines = {_line(_flips([g], (1,), q), q) for g in generators}
                lines.add(_line(_flips(generators, [1] * len(generators), q), q))
            total = {line: mechanism.probability * (q - 1) / q ** rank for line in lines}
        for line, chance in total.items():
            seen(line, chance)

    def combined(line):
        # Independent errors on one line, each a uniform power of it when it happens.
        left = 1.0
        for chance in chances.get(line, ()):
            left *= 1 - chance * q / (q - 1)
        return (q - 1) / q * (1 - left)

    edges, done = [], set()
    for i, j in zip(first.tolist(), second.tolist()):
        detectors, observables = errors.flips(i)
        if j >= 0:
            more, extra = errors.flips(j)
            detectors = {**detectors, **more}
            for k, v in extra.items():
                observables[k] = (observables.get(k, 0) + v) % q
        observables = {k: v for k, v in observables.items() if v}
        line = _line(tuple(sorted(detectors.items())) + tuple(sorted((nd + k, v) for k, v in observables.items())), q)
        if j < 0:
            chance = combined(line)
        else:
            # One mechanism that flips the two detectors by powers of its own choosing.
            mechanism = mechanisms[int(errors.mechanism[i])]
            rank = _rank([dict(g) for g in mechanism.generators], q)
            chance = mechanism.probability * (q - 1) ** 2 / q ** rank
        if (line, j >= 0) not in done:
            done.add((line, j >= 0))
            edges.append((detectors, observables, chance))
    edges.sort(key=lambda edge: (sorted(edge[0].items()), sorted(edge[1].items())))
    return edges, len(large), len(only), partial


def _bends(at: list, ends: list) -> list:
    """
    How far to the side the middle of each edge goes, so that no two lie on each other and none
    runs through a third detector.  `ends` is the detectors of each edge, sorted.
    """
    cells: dict = {}
    for t, point in enumerate(at):
        cells.setdefault(tuple(int(math.floor(v)) for v in point), []).append(t)

    def near(point):
        base = [int(math.floor(v)) for v in point]
        for dx, dy, dz in itertools.product((-1, 0, 1), repeat=3):
            yield from cells.get((base[0] + dx, base[1] + dy, base[2] + dz), ())

    def through(u, v):
        start, end = at[u], at[v]
        length = math.dist(start, end)
        if not length:
            return False
        along = [(b - a) / length for a, b in zip(start, end)]
        for step in range(1, int(length / 0.5) + 1):
            for t in near([a + 0.5 * step * d for a, d in zip(start, along)]):
                if t in (u, v):
                    continue
                offset = [p - a for p, a in zip(at[t], start)]
                distance = sum(o * d for o, d in zip(offset, along))
                if 0.1 < distance < length - 0.1 and math.dist(offset, [distance * d for d in along]) < 0.12:
                    return True
        return False

    count: dict = {}
    for pair in ends:
        count[pair] = count.get(pair, 0) + 1
    index: dict = {}
    made = []
    for pair in ends:
        i = index.get(pair, 0)
        index[pair] = i + 1
        bend = 0.3 * (i - (count[pair] - 1) / 2)
        if len(pair) == 2 and through(*pair):
            bend += 0.15 * math.dist(at[pair[0]], at[pair[1]])
        made.append(bend)
    return made


def _matchgraph_scene(model, coordinates) -> _Scene:
    if not isinstance(model, DetectorErrorModel):
        model = DetectorErrorModel.from_circuit(model)
    edges, large, only, partial = _chance_edges(model)
    count = model.num_detectors
    _check_size(count + 2 * len(edges), _MOST_3D,
                "matchgraph_3d_gltf of fewer rounds is smaller, and `ticks` chooses them in the circuit diagrams.")
    if coordinates is not None:
        given = [_point(coordinates[t], f"Detector {t}") for t in range(count)]
        place = _scaled(sorted({(c[0], c[1]) for c in given}))
        heights = _scaled(sorted({(c[2], 0.0) for c in given}))
        # One unit between the nearest places, and between the nearest heights.
        at = [(place(c[0], c[1])[0], heights(c[2], 0.0)[0], place(c[0], c[1])[1]) for c in given]
    else:
        flat = _graph_positions(count, edges, None)
        place = _scaled(sorted({(float(x), float(y)) for x, y in flat}))
        at = [(x, 0.0, y) for x, y in (place(float(a), float(b)) for a, b in flat)]
    # Detectors at one point go side by side.
    taken: dict = {}
    for t, point in enumerate(at):
        k = taken.get(point, 0)
        taken[point] = k + 1
        at[t] = (point[0] + 0.3 * k, point[1], point[2] + 0.3 * k)
    scene = _Scene()
    middle_x, middle_z = (sum(p[i] for p in at) / max(len(at), 1) for i in (0, 2))
    ends_of = [tuple(sorted(detectors)) for detectors, _, _ in edges]
    stubs: dict = {}
    for (detectors, observables, chance), ends, bend in zip(edges, ends_of, _bends(at, ends_of)):
        start = at[ends[0]]
        color = "#d62728" if observables else ("#555555" if len(ends) == 2 else "#999999")
        words = " ".join([f"D{t}:{detectors[t]}" for t in ends]
                         + [f"L{k}:{v}" for k, v in sorted(observables.items())]) + f" chance={chance:g}"
        if len(ends) == 1:
            words = f"boundary {words}"
            # A stub that points away from the middle of the graph, each of a detector's its own way.
            dx, dz = start[0] - middle_x, start[2] - middle_z
            angle = math.atan2(dz, dx) if math.hypot(dx, dz) > 1e-9 else -0.75 * math.pi
            number = stubs.get(ends, 0)
            stubs[ends] = number + 1
            angle += 0.6 * ((number + 1) // 2) * (1 if number % 2 else -1)
            end = (start[0] + 0.6 * math.cos(angle), start[1], start[2] + 0.6 * math.sin(angle))
            scene.boxes.append((end, 0.1, color, "", words))
            path = [start, end]
        else:
            end = at[ends[1]]
            path = [start, end]
            if bend:
                along = [b - a for a, b in zip(start, end)]
                side = (-along[2], 0.0, along[0]) if math.hypot(along[0], along[2]) > 1e-9 else (1.0, 0.0, 0.0)
                size = math.hypot(*side)
                middle = tuple((a + b) / 2 + bend * s / size for a, b, s in zip(start, end, side))
                path = [start, middle, end]
        scene.lines.extend((a, b, color, words) for a, b in zip(path, path[1:]))
        centre = path[1] if len(path) == 3 else tuple((a + b) / 2 for a, b in zip(*path))
        scene.boxes.append((centre, 0.04, color, "", words))
    for t, point in enumerate(at):
        where = "" if coordinates is None else f" at ({', '.join(f'{float(v):g}' for v in coordinates[t])})"
        scene.boxes.append((point, 0.18, "#1f77b4", str(t), f"D{t}{where}"))
    scene.legend = [("#1f77b4", "detector"), ("#555555", "edge"), ("#d62728", "edge that flips an observable"),
                    ("#999999", "edge to the boundary, with a mark at its end")]
    scene.note = ("The chance of an edge is that of its flips, with a nonzero power. "
                  f"{'At least ' if partial else ''}{large} errors with more than two detectors and {only} "
                  "that flip only an observable are not shown.")
    return scene


# ----------------------------------------------------------------------- glTF

# The 8 corners of a cube of side 1 and its 12 triangles, counterclockwise seen from outside.
_CORNERS = [(x - 0.5, y - 0.5, z - 0.5) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
_TRIANGLES = [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
              2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]


def _linear(color: str) -> list:
    """The base color factor of "#rrggbb", which glTF takes in linear light."""
    made = []
    for i in (1, 3, 5):
        c = int(color[i:i + 2], 16) / 255
        made.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return made + [1.0]


def _gltf(scene: _Scene) -> str:
    """The scene as a glTF 2.0 file with its buffer inside."""
    data = bytearray()
    views, accessors, meshes, nodes, materials = [], [], [], [], []
    colors = {}

    def accessor(values: list, component: int, kind: str, code: str, target: int) -> int:
        flat = [v for row in values for v in row] if kind == "VEC3" else values
        while len(data) % 4:
            data.append(0)
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": struct.calcsize(code) * len(flat),
                      "target": target})
        data.extend(struct.pack(f"<{len(flat)}{code}", *flat))
        made = {"bufferView": len(views) - 1, "componentType": component, "count": len(values), "type": kind}
        if kind == "VEC3":
            # Rounded as the floats are stored.
            stored = [struct.unpack("<3f", struct.pack("<3f", *row)) for row in values]
            made["min"] = [min(row[i] for row in stored) for i in range(3)]
            made["max"] = [max(row[i] for row in stored) for i in range(3)]
        accessors.append(made)
        return len(accessors) - 1

    def material(color: str) -> int:
        if color not in colors:
            colors[color] = len(materials)
            materials.append({"name": color, "pbrMetallicRoughness": {
                "baseColorFactor": _linear(color), "metallicFactor": 0.0, "roughnessFactor": 1.0}})
        return colors[color]

    by_color: dict = {}
    for start, end, color, *_ in scene.lines:
        by_color.setdefault(color, []).extend((start, end))
    for color, points in by_color.items():
        meshes.append({"primitives": [{"attributes": {"POSITION": accessor(points, 5126, "VEC3", "f", 34962)},
                                       "mode": 1, "material": material(color)}]})
        nodes.append({"name": f"lines {color}", "mesh": len(meshes) - 1})
    if scene.boxes:
        corners = accessor(_CORNERS, 5126, "VEC3", "f", 34962)
        indices = accessor(_TRIANGLES, 5123, "SCALAR", "H", 34963)
        cube = {}
        for centre, size, color, _, name in scene.boxes:
            if color not in cube:
                cube[color] = len(meshes)
                meshes.append({"primitives": [{"attributes": {"POSITION": corners}, "indices": indices,
                                               "material": material(color)}]})
            nodes.append({"name": name, "mesh": cube[color], "translation": list(centre), "scale": [size] * 3})
    # glTF has no empty lists, so a scene without lines and boxes is the asset alone.
    made = {"asset": {"version": "2.0", "generator": "sdim"}}
    if nodes:
        made.update(scene=0, scenes=[{"nodes": list(range(len(nodes)))}], nodes=nodes, meshes=meshes,
                    materials=materials, accessors=accessors, bufferViews=views,
                    buffers=[{"byteLength": len(data), "uri": "data:application/octet-stream;base64,"
                              + base64.b64encode(data).decode("ascii")}])
    return json.dumps(made, separators=(",", ":"))


# ----------------------------------------------------------------------- HTML

_VIEWER = r"""
const canvas = document.getElementById("view"), tip = document.getElementById("tip");
const ctx = canvas.getContext("2d");
const points = scene.lines.flatMap(l => [l[0], l[1]]).concat(scene.boxes.map(b => b[0]));
const centre = [0, 1, 2].map(i => points.reduce((a, p) => a + p[i] / points.length, 0));
let yaw, pitch, zoom, panX, panY, base = 1, drawn = [], edges = [], pinned = "";
// The scale and shift with which the scene, as it is now turned, fills the window.
function fit() {
  zoom = 1; panX = 0; panY = 0; base = 1;
  const seen = points.map(project);
  if (seen.length) {
    const [u0, u1, v0, v1] = [[0, Math.min], [0, Math.max], [1, Math.min], [1, Math.max]]
      .map(([i, best]) => seen.reduce((a, p) => best(a, p[i]), seen[0][i]));
    const top = document.getElementById("bar").offsetHeight + 16;
    const width = canvas.clientWidth, height = canvas.clientHeight - top;
    // The 0.4 is for the boxes, which reach beyond their centres.
    base = Math.min(Math.max(1, width - 60) / (u1 - u0 + 0.4), Math.max(1, height - 40) / (v1 - v0 + 0.4));
    panX = -((u0 + u1) / 2 - width / 2) * base;
    panY = top / 2 - ((v0 + v1) / 2 - canvas.clientHeight / 2) * base;
  }
  draw();
}
function reset() { yaw = 0.6; pitch = 0.45; fit(); }
function project(p) {
  const x = p[0] - centre[0], y = p[1] - centre[1], z = p[2] - centre[2];
  const u = x * Math.cos(yaw) - z * Math.sin(yaw), w = x * Math.sin(yaw) + z * Math.cos(yaw);
  const v = y * Math.cos(pitch) - w * Math.sin(pitch), depth = y * Math.sin(pitch) + w * Math.cos(pitch);
  const scale = zoom * base;
  return [canvas.clientWidth / 2 + panX + u * scale, canvas.clientHeight / 2 + panY - v * scale, depth, scale];
}
function draw() {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  // All lines first, so that none crosses out a label, then the boxes, far things first.
  edges = [];
  for (const [a, b, color, name] of scene.lines) {
    const p = project(a), q = project(b);
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(p[0], p[1]);
    ctx.lineTo(q[0], q[1]);
    ctx.stroke();
    if (name) edges.push({p, q, name});
  }
  const items = scene.boxes.map(([c, size, color, label, name]) => {
    const p = project(c);
    return {p, half: Math.max(1.5, size * p[3] / 2), color, label, name};
  });
  items.sort((a, b) => a.p[2] - b.p[2]);
  drawn = [];
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const item of items) {
    const [x, y] = item.p, h = item.half;
    ctx.fillStyle = item.color;
    ctx.fillRect(x - h, y - h, 2 * h, 2 * h);
    ctx.strokeStyle = "#333333";
    ctx.strokeRect(x - h, y - h, 2 * h, 2 * h);
    if (item.label && h > 7) {
      const size = Math.min(16, Math.max(7, 2.6 * h / Math.max(2, item.label.length)));
      ctx.font = size + "px monospace";
      const dark = item.color === "#000000" || item.color === "#444444" || item.color === "#1f77b4";
      ctx.fillStyle = dark ? "#ffffff" : "#000000";
      ctx.fillText(item.label, x, y);
    }
    drawn.push(item);
  }
}
// The name of the box under the pointer or, off every box, the names of all the lines near it, the
// line painted last first.  "" for neither.
function under(e) {
  const box = canvas.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top;
  let found = "";
  for (const item of drawn)
    if (Math.abs(item.p[0] - x) <= item.half + 2 && Math.abs(item.p[1] - y) <= item.half + 2) found = item.name;
  if (found) return found;
  const near = new Set();
  for (let i = edges.length - 1; i >= 0; i--) {
    const {p, q, name} = edges[i], dx = q[0] - p[0], dy = q[1] - p[1];
    const t = Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / (dx * dx + dy * dy || 1)));
    if (Math.hypot(x - p[0] - t * dx, y - p[1] - t * dy) < 6) near.add(name);
  }
  return [...near].join("\n");
}
let last = null, start = null;
canvas.addEventListener("pointerdown", e => {
  last = start = [e.clientX, e.clientY];
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointerup", e => {
  // A click, not a drag, keeps what it is on in the bar, until the next click.
  if (start && Math.hypot(e.clientX - start[0], e.clientY - start[1]) < 4) {
    pinned = under(e);
    tip.textContent = pinned;
  }
  last = start = null;
});
canvas.addEventListener("pointermove", e => {
  if (last) {
    const dx = e.clientX - last[0], dy = e.clientY - last[1];
    if (e.shiftKey || e.buttons === 2) { panX += dx; panY += dy; }
    else { yaw += dx * 0.008; pitch = Math.max(-1.55, Math.min(1.55, pitch + dy * 0.008)); }
    last = [e.clientX, e.clientY];
    draw();
    return;
  }
  tip.textContent = under(e) || pinned;
});
canvas.addEventListener("wheel", e => { e.preventDefault(); zoom *= Math.exp(-e.deltaY * 0.0012); draw(); },
                        {passive: false});
canvas.addEventListener("contextmenu", e => e.preventDefault());
document.getElementById("reset").addEventListener("click", reset);
window.addEventListener("resize", fit);
reset();
"""

_STYLE = ("canvas{display:block;width:100vw;height:100vh;touch-action:none;cursor:grab}"
          "#bar{position:fixed;left:8px;top:8px;background:#ffffffd0;padding:4px 8px;border:1px solid #ccc;"
          "font-size:13px}#tip{font-family:monospace;min-height:1.2em;white-space:pre}#legend span{display:inline-block;margin-right:12px}"
          "#legend i{display:inline-block;width:10px;height:10px;margin-right:4px;border:1px solid #333}")


def _json(value) -> str:
    """JSON that can stand inside a script element."""
    return json.dumps(value, separators=(",", ":")).replace("<", "\\u003c")


def _view(scene: _Scene, title: str) -> str:
    legend = "".join(f'<span><i style="background:{color}"></i>{meaning}</span>' for color, meaning in scene.legend)
    body = ('<canvas id="view"></canvas>\n<div id="bar">Drag to turn, shift drag to move, wheel to zoom, '
            'point or click to read. <button id="reset">Reset view</button>'
            f'<div id="legend">{legend}</div><div id="note">{scene.note}</div><div id="tip"></div></div>\n'
            f'<script>\n"use strict";\nconst scene = {_json({"lines": scene.lines, "boxes": scene.boxes})};'
            f'{_VIEWER}</script>')
    return _page(title, body, _STYLE)


def timeline_3d_gltf(circuit: Circuit, coordinates=None, *, ticks=None, noise: bool = True) -> str:
    """
    A circuit over time as a 3D model.

    Args:
        circuit (Circuit): Any circuit.
        coordinates (mapping or sequence, optional): qudit -> (x, y, ...), as in `timeslice_svg`.
        ticks (int or iterable of int, optional): As in `timeslice_svg`.
        noise (bool): Draw N1 and N2.  Defaults to True.

    Returns:
        str: A glTF 2.0 file (.gltf) with its data inside.  Time goes up, one step per layer of
            `timeslice_svg`.  Each gate is a box whose node name says its label, tick and qudits.
    """
    return _gltf(_timeline_scene(circuit, coordinates, noise, ticks))


def timeline_3d_html(circuit: Circuit, coordinates=None, *, ticks=None, noise: bool = True) -> str:
    """
    `timeline_3d_gltf` as an HTML page that draws it, with the labels on the boxes.

    Returns:
        str: The HTML text.  It loads nothing from the network.

    Raises:
        ValueError: If the page would be too slow to turn (then choose `ticks`).
    """
    scene = _timeline_scene(circuit, coordinates, noise, ticks)
    _check_size(len(scene.boxes), _MOST_3D, "Choose fewer with `ticks`, such as ticks=range(10).")
    return _view(scene, "Circuit over time")


def matchgraph_3d_gltf(model, coordinates=None) -> str:
    """
    The matching graph of a model as a 3D model.

    Args:
        model (DetectorErrorModel or Circuit): A circuit is turned into its model first.
        coordinates (mapping or sequence, optional): The coordinates of each detector, such as the
            detector_coords of sdim.stim_io.from_stim.  A third one goes up.  Without them the
            detectors lie in a plane, by their distance from the boundary.

    Returns:
        str: A glTF 2.0 file.  The chance in the name of an edge is that the model's errors flip
            exactly its detectors and observables, with a nonzero power when q > 2.  Edges that flip
            an observable are red.  Edges to the boundary are
            stubs that end in a small mark, gray unless they flip one.  Errors that flip more than two detectors are not in the graph.
    """
    return _gltf(_matchgraph_scene(model, coordinates))


def matchgraph_3d_html(model, coordinates=None) -> str:
    """
    `matchgraph_3d_gltf` as an HTML page that draws it.

    Returns:
        str: The HTML text.  It loads nothing from the network.
    """
    return _view(_matchgraph_scene(model, coordinates), "Matching graph")
