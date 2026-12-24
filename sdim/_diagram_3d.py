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
from .circuit import Circuit
from .dem import DetectorErrorModel
from .gatedata import _is_prime_dimension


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


def _without(basis: list, target: int, q: int) -> list:
    """A basis of the vectors of the span of `basis` that are zero at `target`."""
    pivot = next((v for v in basis if target in v), None)
    if pivot is None:
        return basis
    inverse = pow(pivot[target], -1, q)
    made = []
    for vector in basis:
        if vector is pivot:
            continue
        if target in vector:
            factor = vector[target] * inverse % q
            vector = {t: v for t in vector.keys() | pivot.keys()
                      if (v := (vector.get(t, 0) - factor * pivot.get(t, 0)) % q)}
        made.append(vector)
    return made


def _reduced(vectors: list, q: int) -> tuple:
    """The reduced row echelon basis of sparse vectors, the same for any basis of one span."""
    rows: dict = {}
    for vector in vectors:
        vector = {t: v % q for t, v in vector.items() if v % q}
        for pivot, row in rows.items():
            if pivot in vector:
                vector = _plus(vector, row, -vector[pivot], q)
        if vector:
            pivot = min(vector)
            inverse = pow(vector[pivot], -1, q)
            vector = {t: v * inverse % q for t, v in vector.items()}
            rows = {p: _plus(row, vector, -row[pivot], q) if pivot in row else row for p, row in rows.items()}
            rows[pivot] = vector
    return tuple(tuple(sorted(rows[p].items())) for p in sorted(rows))


def _plus(a: dict, b: dict, factor: int, q: int) -> dict:
    return {t: v for t in a.keys() | b.keys() if (v := (a.get(t, 0) + factor * b.get(t, 0)) % q)}


def _variants(vector: dict, free: list, q: int) -> list:
    """`vector` plus every sum of the observable flips `free`."""
    made = [vector]
    for other in free:
        made = [_plus(v, other, a, q) for v in made for a in range(q)]
    return made


class _About(float):
    """A chance that was not worked out exactly, see _combined."""


# The most different powers of an edge that are kept apart.
_MOST_POWERS = 4096


def _candidates(rows: list, nd: int, q: int) -> list:
    """
    The sets of one or two detectors that a vector of the span can have, from its reduced row
    echelon basis.  A vector's coefficients are its values at the pivots, so one with two detectors
    at most takes two rows at most, whose other detectors cancel.
    """
    made, tails = set(), {}
    for row in rows:
        detectors = [t for t in sorted(row) if t < nd]
        if not detectors:
            continue
        if len(detectors) <= 2:
            made.add(tuple(detectors))
        # The other detectors of the row, the first made 1: rows that agree in these can cancel.
        inverse = pow(row[detectors[1]], -1, q) if len(detectors) > 1 else 0
        tail = tuple((t, row[t] * inverse % q) for t in detectors[1:])
        tails.setdefault(tail, []).append(detectors[0])
    for pivots in tails.values():
        made.update(itertools.combinations(pivots, 2))
    return sorted(made, key=lambda chosen: (len(chosen), chosen))


def _combined(uniform: list, fixed: list, q: int) -> float:
    """
    The chance that independent errors on one edge move it, each by a power of the edge.

    `uniform` holds the chance of each error that takes every nonzero power equally often: it is
    then uniform over all q powers with the chance u = c q / (q - 1), and one such error makes the
    sum uniform.  `fixed` holds the {power: chance} of each table, added as powers mod q.
    """
    left = 1.0
    for chance in uniform:
        left *= 1 - chance * q / (q - 1)
    mixed = (1 - left) * (q - 1) / q
    if not fixed:
        return uniform[0] if len(uniform) == 1 else mixed
    law = {0: 1.0}
    about = False
    for powers in fixed:
        total = math.fsum(powers.values())
        if about or len(law) * len(powers) > 1 << 20:
            # Too many powers to add: take it that no two errors cancel.
            law, about = {0: law[0] * (1 - total), 1: 1 - law[0] * (1 - total)}, True
            continue
        made: dict = {}
        for a, p in law.items():
            for b, r in [(0, 1 - total), *powers.items()]:
                power = (a + b) % q
                made[power] = made.get(power, 0.0) + p * r
        law = made
        if len(law) > _MOST_POWERS:
            law, about = {0: law.get(0, 0.0), 1: 1 - law.get(0, 0.0)}, True
    chance = mixed + left * (1 - law.get(0, 0.0))
    return _About(chance) if about else chance


def _chance_edges(model: DetectorErrorModel) -> tuple:
    """
    ([(detectors, observables, chance)], large, only): the edges of the matching graph and the numbers
    of errors that can flip more than two detectors, or observables alone, which the graph leaves out.

    An error that happens is a uniform element of the span of its generators, or a row of its table.
    An edge is one or two detectors with the powers that they flip by, and its chance that of exactly
    those flips with any nonzero power.  At q > 2 an error that flips two detectors each on its own
    makes one edge for both with whatever powers, whose powers are "*": its chance is that both
    detectors move, and independent errors of it are combined as
    s (1 - prod(1 - c / s)) with s = ((q - 1) / q) ** 2.  The errors of other edges are combined by
    _combined.  Observable flips too many to name (more than 4096) are one edge with "*", and an
    observable marked "*" moves by any power, zero included.
    """
    q, nd = int(model.dimension), int(model.num_detectors)
    if not _is_prime_dimension(q):
        raise ValueError(f"the matching graph needs a prime dimension, not {q}")
    large = only = 0
    spans: dict = {}            # reduced basis -> the chance that an error of this span happens
    # edge -> the chances of the independent errors that make it, and the powers of those of a table
    chances: dict = {}
    tables: dict = {}

    def line(flips: dict):
        """The flips up to a multiple, as a key."""
        first = flips[min(flips)]
        inverse = pow(first, -1, q)
        return tuple(sorted((t, v * inverse % q) for t, v in flips.items()))

    for mechanism in model.mechanisms:
        if not mechanism.probability:
            continue
        generators = [{int(t): int(v) % q for t, v in g.items() if int(v) % q} for g in mechanism.generators]
        if mechanism.table is None:
            basis = _reduced(generators, q)
            if basis:
                spans[basis] = 1 - (1 - spans.get(basis, 0.0)) * (1 - mechanism.probability)
            continue
        rows: dict = {}
        many = alone = False
        for coefficients, p in zip(mechanism.table.coefficients.tolist(), mechanism.table.probabilities.tolist()):
            flips: dict = {}
            for a, generator in zip(coefficients, generators):
                flips = _plus(flips, generator, a, q)
            if not p or not flips:
                continue
            degree = sum(t < nd for t in flips)
            if degree > 2:
                many = True
            elif not degree:
                alone = True
            else:
                key = ("line", line(flips))
                # The power of the edge, whose first value is 1.
                power = flips[min(flips)]
                powers = rows.setdefault(key, {})
                powers[power] = powers.get(power, 0.0) + p
        large, only = large + many, only + alone
        for key, powers in rows.items():
            tables.setdefault(key, []).append(powers)

    for basis, probability in spans.items():
        basis = [dict(v) for v in basis]
        rows, rank = basis, len(basis)
        if q == 2 and rank <= 8:
            # Few enough to list, and a line is one vector.
            vectors = [set()]
            for vector in basis:
                vectors += [v ^ vector.keys() for v in vectors]
            many = alone = False
            for vector in vectors[1:]:
                degree = sum(t < nd for t in vector)
                if degree > 2:
                    many = True
                elif not degree:
                    alone = True
                else:
                    key = ("line", tuple((t, 1) for t in sorted(vector)))
                    chances.setdefault(key, []).append(probability / 2 ** rank)
            large, only = large + many, only + alone
            continue

        def inside(chosen) -> list:
            """A basis of the span's vectors with no detector but the chosen ones."""
            made = [row for row in rows if min(row) >= nd or min(row) in chosen]
            for target in sorted({t for row in made for t in row if t < nd and t not in chosen}):
                made = _without(made, target, q)
            return made

        nothing = inside(())
        only += bool(nothing)
        # The vectors with at most two detectors are fewer than the span: some have more.
        few = q ** len(nothing)
        for chosen in _candidates(rows, nd, q):
            space = inside(chosen)
            # One vector for each detector that can be set on its own, the value 1 there.
            own, free = {}, space
            for t in chosen:
                pivot = next((v for v in free if t in v), None)
                if pivot is None:
                    continue
                inverse = pow(pivot[t], -1, q)
                pivot = {k: v * inverse % q for k, v in pivot.items()}
                free = _without(free, t, q)
                own = {u: _plus(v, pivot, -v.get(t, 0), q) for u, v in own.items()}
                own[t] = pivot
            if len(chosen) == 1:
                few += q ** len(space) - q ** len(nothing)
            else:
                a, b = chosen
                few += q ** len(space) - q ** len(inside((a,))) - q ** len(inside((b,))) + q ** len(nothing)
            if len(own) == 2 and q > 2:
                observables = sorted({k - nd for v in own.values() for k in v if k >= nd}
                                     | {k - nd for v in free for k in v})
                key = ("pair", chosen, tuple(observables))
                chance = probability * (q - 1) ** 2 * q ** (len(space) - 2) / q ** rank
                chances.setdefault(key, []).append(chance)
                continue
            if len(own) == 2:
                vectors = [_plus(own[chosen[0]], own[chosen[1]], 1, q)]
            elif len(own) == 1:
                vectors = list(own.values())
                # Both detectors in one ratio, or else the edge of one of them.
                if not all(t in vectors[0] for t in chosen):
                    continue
            else:
                continue
            share = probability * (q - 1) / q ** rank
            if q ** len(free) > 4096:
                # Too many observable flips to name one by one: one edge for all of them.
                for vector in vectors:
                    detectors = tuple((t, v) for t, v in line(vector) if t < nd)
                    observables = sorted({k - nd for v in (vector, *free) for k in v if k >= nd})
                    key = ("open", detectors, tuple(observables))
                    chances.setdefault(key, []).append(share * q ** len(free))
                continue
            for vector in vectors:
                for flips in _variants(vector, free, q):
                    key = ("line", line(flips))
                    chances.setdefault(key, []).append(share)
        large += q ** rank > few

    edges = []
    for key in {**chances, **tables}:
        kind, *what = key
        found = chances.get(key, [])
        if kind == "pair":
            # Both detectors, each by a power of its own: only spans make these.
            share = ((q - 1) / q) ** 2
            left = 1.0
            for chance in found:
                left *= 1 - chance / share
            chance = found[0] if len(found) == 1 else share * (1 - left)
        else:
            chance = _combined(found, tables.get(key, []), q)
        if kind == "line":
            detectors = {t: v for t, v in what[0] if t < nd}
            observables = {t - nd: v for t, v in what[0] if t >= nd}
        elif kind == "open":
            detectors, observables = dict(what[0]), dict.fromkeys(what[1], "*")
        else:
            detectors = dict.fromkeys(what[0], "*")
            observables = dict.fromkeys(what[1], "*")
        edges.append((detectors, observables, chance))
    edges.sort(key=lambda edge: (sorted(edge[0]), sorted(edge[1]), str(edge)))
    return edges, large, only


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
    edges, large, only = _chance_edges(model)
    count = model.num_detectors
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
                         + [f"L{k}:{v}" for k, v in sorted(observables.items())])
        words += f" chance={'about ' if isinstance(chance, _About) else ''}{chance:g}"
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
    scene.note = ("The chance of an edge is that of its flips, with a nonzero power"
                  + (". D0:* D1:* is both detectors moving, each by a power of its own"
                     if any("*" in d.values() for d, _, _ in edges) else "")
                  + (". An observable marked * moves by any power, zero included"
                     if any("*" in o.values() for _, o, _ in edges) else "")
                  + (f'. "About" marks a chance from errors with more than {_MOST_POWERS} powers, taken '
                     "as if none cancelled" if any(isinstance(c, _About) for _, _, c in edges) else "") + ". "
                  f"{large} errors can flip more than two detectors and {only} can flip only an observable. "
                  "Those flips are not shown.")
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
            exactly its detectors and observables, with a nonzero power when q > 2.  "D0:* D1:*" is one edge
            for the errors that move each of two detectors by a power of its own.  Edges that flip
            an observable are red.  Edges to the boundary are
            stubs that end in a small mark, gray unless they flip one.  Errors that flip more than two detectors are not in the graph.
    """
    return _gltf(_matchgraph_scene(model, coordinates))


def matchgraph_3d_html(model, coordinates=None) -> str:
    """
    `matchgraph_3d_gltf` as an HTML page that draws it.

    Returns:
        str: The HTML text.  It loads nothing from the network.

    Raises:
        ValueError: If the page would be too slow to turn (matchgraph_3d_gltf has no such limit).
    """
    scene = _matchgraph_scene(model, coordinates)
    _check_size(len(scene.boxes), _MOST_3D, "matchgraph_3d_gltf writes a graph of any size.")
    return _view(scene, "Matching graph")
