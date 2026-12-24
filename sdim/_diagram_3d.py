"""
3D diagrams: a circuit over time and a matching graph, as glTF and as an HTML page with a viewer.

Both are first a scene of line segments and boxes.  In glTF, y is up: a circuit's time goes up and
its qudits lie in the x, z plane at their coordinates.  The page draws the scene on a canvas with a
small viewer written here, so it needs no network and no library.
"""

from __future__ import annotations

import base64
import json
import math
import struct

from ._diagram_slices import _FAMILIES, _layers, _page, _positions, _used
from ._diagrams import _graph, _positions as _graph_positions
from .circuit import Circuit


class _Scene:
    """
    lines: (start, end, color) or (start, end, color, name); boxes: (centre, size, color, label, name).
    A point is (x, y, z) and a color "#rrggbb".  legend: (color, meaning) of what the scene holds.
    """

    def __init__(self):
        self.lines, self.boxes, self.legend = [], [], []


# (family, color, meaning) as the timeline draws them.
_KINDS = (("clifford", "#f4f4f4", "gate"), ("control", "#000000", "control"), ("pauli", _FAMILIES["pauli"], "Pauli"),
          ("measure", _FAMILIES["measure"], "measurement"), ("reset", _FAMILIES["reset"], "reset"),
          ("noise", _FAMILIES["noise"], "noise"), ("magic", _FAMILIES["magic"], "non-Clifford or Pauli product"),
          ("feedback", _FAMILIES["feedback"], "controlled by a record"))


def _timeline_scene(circuit: Circuit, coordinates, noise: bool) -> _Scene:
    scene = _Scene()
    layers = _layers(circuit, noise)
    at = _positions(circuit.num_qudits, coordinates, _used(layers))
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


def _matchgraph_scene(model, coordinates) -> _Scene:
    model, edges = _graph(model)
    count = model.num_detectors
    if coordinates is not None:
        raw = []
        for t in range(count):
            c = [float(v) for v in coordinates[t]][:3]
            c += [0.0] * (3 - len(c))
            raw.append((c[0], c[2], c[1]))
    else:
        raw = [(float(x), 0.0, float(y)) for x, y in _graph_positions(count, edges, None)]
    # The nearest two detectors end up about one apart.
    lengths = [sum((raw[u][i] - raw[v][i]) ** 2 for i in range(3)) ** 0.5
               for detectors, _, _ in edges if len(detectors) == 2 for u, v in [sorted(detectors)]]
    unit = min((length for length in lengths if length > 0), default=1.0)
    low = [min((p[i] for p in raw), default=0.0) for i in range(3)]
    at = [tuple((p[i] - low[i]) / unit for i in range(3)) for p in raw]
    scene = _Scene()
    middle_x, middle_z = (sum(p[i] for p in at) / max(len(at), 1) for i in (0, 2))
    for detectors, observables, probability in edges:
        ends = sorted(detectors)
        start = at[ends[0]]
        if len(ends) == 2:
            end = at[ends[1]]
        else:
            # A stub that points away from the middle of the graph.
            dx, dz = start[0] - middle_x, start[2] - middle_z
            length = math.hypot(dx, dz)
            dx, dz = (dx / length, dz / length) if length > 1e-9 else (-0.707, -0.707)
            end = (start[0] + 0.6 * dx, start[1], start[2] + 0.6 * dz)
        color = "#d62728" if observables else ("#555555" if len(ends) == 2 else "#999999")
        words = " ".join([f"D{t}:{detectors[t]}" for t in ends]
                         + [f"L{k}:{v}" for k, v in sorted(observables.items())]) + f" p={probability:g}"
        if len(ends) == 1:
            words = f"boundary {words}"
            scene.boxes.append((end, 0.1, color, "", words))
        scene.lines.append((start, end, color, words))
        scene.boxes.append((tuple((a + b) / 2 for a, b in zip(start, end)), 0.04, color, "", words))
    for t, point in enumerate(at):
        where = "" if coordinates is None else f" at ({', '.join(f'{float(v):g}' for v in coordinates[t])})"
        scene.boxes.append((point, 0.18, "#1f77b4", str(t), f"D{t}{where}"))
    scene.legend = [("#1f77b4", "detector"), ("#555555", "edge"), ("#d62728", "edge that flips an observable"),
                    ("#999999", "edge to the boundary, with a mark at its end")]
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
    base = Math.max(1, Math.min((width - 60) / Math.max(u1 - u0, 0.5), (height - 40) / Math.max(v1 - v0, 0.5)));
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
// The name of the box under the pointer, or of the line nearest to it, "" for neither.
function under(e) {
  const box = canvas.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top;
  let found = "";
  for (const item of drawn)
    if (Math.abs(item.p[0] - x) <= item.half + 2 && Math.abs(item.p[1] - y) <= item.half + 2) found = item.name;
  if (found) return found;
  let best = 6;
  for (const {p, q, name} of edges) {
    const dx = q[0] - p[0], dy = q[1] - p[1];
    const t = Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / (dx * dx + dy * dy || 1)));
    const distance = Math.hypot(x - p[0] - t * dx, y - p[1] - t * dy);
    if (distance < best) { best = distance; found = name; }
  }
  return found;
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
          "font-size:13px}#tip{font-family:monospace;min-height:1.2em}#legend span{display:inline-block;margin-right:12px}"
          "#legend i{display:inline-block;width:10px;height:10px;margin-right:4px;border:1px solid #333}")


def _json(value) -> str:
    """JSON that can stand inside a script element."""
    return json.dumps(value, separators=(",", ":")).replace("<", "\\u003c")


def _view(scene: _Scene, title: str) -> str:
    legend = "".join(f'<span><i style="background:{color}"></i>{meaning}</span>' for color, meaning in scene.legend)
    body = ('<canvas id="view"></canvas>\n<div id="bar">Drag to turn, shift drag to move, wheel to zoom, '
            'point or click to read. <button id="reset">Reset view</button>'
            f'<div id="legend">{legend}</div><div id="tip"></div></div>\n'
            f'<script>\n"use strict";\nconst scene = {_json({"lines": scene.lines, "boxes": scene.boxes})};'
            f'{_VIEWER}</script>')
    return _page(title, body, _STYLE)


def timeline_3d_gltf(circuit: Circuit, coordinates=None, *, noise: bool = True) -> str:
    """
    A circuit over time as a 3D model.

    Args:
        circuit (Circuit): Any circuit.
        coordinates (mapping or sequence, optional): qudit -> (x, y, ...), as in `timeslice_svg`.
        noise (bool): Draw N1 and N2.  Defaults to True.

    Returns:
        str: A glTF 2.0 file (.gltf) with its data inside.  Time goes up, one step per layer of
            `timeslice_svg`.  Each gate is a box whose node name says its label, tick and qudits.
    """
    return _gltf(_timeline_scene(circuit, coordinates, noise))


def timeline_3d_html(circuit: Circuit, coordinates=None, *, noise: bool = True) -> str:
    """
    `timeline_3d_gltf` as an HTML page that draws it, with the labels on the boxes.

    Returns:
        str: The HTML text.  It loads nothing from the network.
    """
    return _view(_timeline_scene(circuit, coordinates, noise), "Circuit over time")


def matchgraph_3d_gltf(model, coordinates=None) -> str:
    """
    The matching graph of a model as a 3D model.

    Args:
        model (DetectorErrorModel or Circuit): A circuit is turned into its model first.
        coordinates (mapping or sequence, optional): The coordinates of each detector, such as the
            detector_coords of sdim.stim_io.from_stim.  A third one goes up.  Without them the
            detectors lie in a plane, by their distance from the boundary.

    Returns:
        str: A glTF 2.0 file.  Edges that flip an observable are red.  Edges to the boundary are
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
