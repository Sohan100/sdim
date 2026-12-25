"""
A page that walks through a circuit layer by layer and follows Pauli errors through its gates.

The reader puts X^a Z^b on a qudit before any layer.  The page carries it through the Clifford
gates and shows the error on each qudit, the measurement records that it shifts and the detectors
and observables that those shift.  Global phases are not kept.  The page is one file that loads
nothing, with the layers of sdim._diagram_slices.
"""

from __future__ import annotations

from ._diagram_3d import _json
from ._diagram_slices import _FAMILIES, _frame, _layers, _page, _point, _positions, _used
from ._observable_sums import one_added_up
from ._regions import _record_terms
from .circuit import Circuit
from .gatedata import feedback_label, parse_pauli_product

_NOT_CLIFFORD = ("T", "T_INV", "CS", "CS_INV", "CCZ", "CH", "TPP", "TPP_INV")
# What the page follows: the gates of propagate, those that leave an error as it is, and annotations.
_FOLLOWED = ("I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "MUL", "CNOT", "CNOT_INV", "CZ",
             "CZ_INV", "SWAP", "SPP", "SPP_INV", "M", "M_X", "RESET", "FEEDBACK", "N1", "N2", "I_ERROR",
             "II_ERROR", "SWEEP", "TICK", "DETECTOR", "LOGICAL_OBSERVABLE", "OUTPUT_QUBITS", "DECISION",
             "PAULI_EXPECTATION")


def _marks(circuit: Circuit, coordinates, detector_coordinates, count: int) -> list:
    """Where each detector is drawn among the qudits, None where that is not known."""
    if not coordinates or detector_coordinates is None:
        return [None] * count
    _, place = _frame(circuit.num_qudits, coordinates)
    given = detector_coordinates if hasattr(detector_coordinates, "get") else dict(enumerate(detector_coordinates))
    made = []
    for index in range(count):
        c = given.get(index)
        if c is None or not len(c):
            made.append(None)
            continue
        made.append(place(*_point(c, f"Detector {index}")[:2]))
    return made


def _data(circuit: Circuit, coordinates, noise: bool, detector_coordinates=None) -> dict:
    q = circuit.dimension
    operations = circuit.operations
    records, total = {}, 0
    for index, op in enumerate(operations):
        if op.name in _NOT_CLIFFORD:
            raise ValueError(f"{op.name} is not a Clifford gate, so it does not take a Pauli error to a Pauli error.")
        if op.name not in _FOLLOWED:
            raise ValueError(f"The page does not know how to follow errors through {op.name} (operation {index}).")
        if op.name in ("M", "M_X"):
            records[index] = total
            total += 1
    # The record that each FEEDBACK reads.
    reads, seen = {}, 0
    for index, op in enumerate(operations):
        if op.name in ("M", "M_X"):
            seen += 1
        elif op.name == "FEEDBACK":
            record = op.params["rec"]
            reads[index] = record + seen if record < 0 else record
    steps = []
    layers = _layers(circuit, noise)
    for layer in layers:
        gates = []
        for glyph in layer.glyphs:
            op = operations[glyph.index]
            gate = {"n": glyph.name, "q": list(glyph.qudits), "l": list(glyph.labels), "f": glyph.family}
            if glyph.index in records:
                gate["r"] = records[glyph.index]
            if glyph.name == "MUL":
                a = int(op.params.get("a", op.params.get("scalar"))) % q
                gate["a"] = [a, pow(a, -1, q)]
            elif glyph.name == "FEEDBACK":
                gate["p"] = [list(feedback_label(op.params["pauli"], q))]
                gate["r"] = reads[glyph.index]
            elif glyph.name in ("SPP", "SPP_INV"):
                gate["p"] = [[x, z] for _, x, z in parse_pauli_product(op.params["pauli"], q).factors]
            gates.append(gate)
        steps.append({"tick": layer.tick, "part": layer.part, "parts": layer.parts, "gates": gates})
    # The terms of the detectors need the measurements and annotations only, and reading those alone
    # lets the circuit hold gates that _record_terms refuses.
    bare = Circuit(circuit.num_qudits, q, None, circuit.gate_data)
    bare.operations.extend(op for op in operations
                           if op.name in ("M", "M_X", "DETECTOR", "LOGICAL_OBSERVABLE"))
    terms, detectors, observables = _record_terms(one_added_up(bare, places=False))
    return {"q": q, "at": _positions(circuit.num_qudits, coordinates, _used(layers)), "steps": steps, "records": total,
            "detectors": detectors, "observables": observables, "terms": {str(k): v for k, v in terms.items()},
            "fill": _FAMILIES, "marks": _marks(circuit, coordinates, detector_coordinates, detectors)}


# Plain functions of the data, with no use of the page, so that they can be run on their own.
_PROPAGATE = r"""
// Carries the errors [{step, qudit, x, z}] through the circuit.  frames[k] is [x, z] of each qudit
// before step k, the last one after the circuit.  flips[r] is the shift of record r.
function propagate(data, errors) {
  const q = BigInt(data.q);
  const mod = v => ((v % q) + q) % q;
  const x = data.at.map(() => 0n), z = data.at.map(() => 0n);
  const flips = new Array(data.records).fill(0n);
  const frames = [];
  for (let k = 0; k <= data.steps.length; k++) {
    for (const e of errors) if (e.step === k) {
      x[e.qudit] = mod(x[e.qudit] + BigInt(e.x));
      z[e.qudit] = mod(z[e.qudit] + BigInt(e.z));
    }
    frames.push([x.map(Number), z.map(Number)]);
    if (k === data.steps.length) break;
    for (const g of data.steps[k].gates) {
      const [a, b] = g.q;
      let keep;
      switch (g.n) {
        case "H": keep = x[a]; x[a] = mod(-z[a]); z[a] = keep; break;
        case "H_INV": keep = x[a]; x[a] = z[a]; z[a] = mod(-keep); break;
        case "P": z[a] = mod(z[a] + x[a]); break;
        case "P_INV": z[a] = mod(z[a] - x[a]); break;
        case "MUL": x[a] = mod(x[a] * BigInt(g.a[0])); z[a] = mod(z[a] * BigInt(g.a[1])); break;
        case "CNOT": x[b] = mod(x[b] + x[a]); z[a] = mod(z[a] - z[b]); break;
        case "CNOT_INV": x[b] = mod(x[b] - x[a]); z[a] = mod(z[a] + z[b]); break;
        case "CZ": z[a] = mod(z[a] + x[b]); z[b] = mod(z[b] + x[a]); break;
        case "CZ_INV": z[a] = mod(z[a] - x[b]); z[b] = mod(z[b] - x[a]); break;
        case "SWAP": [x[a], x[b]] = [x[b], x[a]]; [z[a], z[b]] = [z[b], z[a]]; break;
        case "M": flips[g.r] = x[a]; z[a] = 0n; break;
        case "M_X": flips[g.r] = z[a]; x[a] = 0n; break;
        case "RESET": x[a] = 0n; z[a] = 0n; break;
        case "FEEDBACK":
          x[a] = mod(x[a] + flips[g.r] * BigInt(g.p[0][0]));
          z[a] = mod(z[a] + flips[g.r] * BigInt(g.p[0][1]));
          break;
        case "SPP":
        case "SPP_INV": {
          // The product W(u) is multiplied into an error that does not commute with it.
          let s = 0n;
          g.q.forEach((v, i) => { s += x[v] * BigInt(g.p[i][1]) - z[v] * BigInt(g.p[i][0]); });
          if (g.n === "SPP_INV") s = -s;
          g.q.forEach((v, i) => { x[v] = mod(x[v] + s * BigInt(g.p[i][0])); z[v] = mod(z[v] + s * BigInt(g.p[i][1])); });
          break;
        }
        // Paulis, noise and SWEEP leave the error as it is.
      }
    }
  }
  const sums = new Array(data.detectors + data.observables).fill(0n);
  for (const [record, list] of Object.entries(data.terms))
    for (const [target, coefficient] of list)
      sums[target] = mod(sums[target] + BigInt(coefficient) * flips[Number(record)]);
  return {frames, flips: flips.map(Number), detectors: sums.slice(0, data.detectors).map(Number),
          observables: sums.slice(data.detectors).map(Number)};
}
"""

_INTERFACE = r"""
const NS = "http://www.w3.org/2000/svg";
const byId = id => document.getElementById(id);
let step = 0, chosen = null, errors = [];
const spacing = 64, margin = 44;
const at = data.at.map(p => p && [p[0] * spacing + margin, p[1] * spacing + margin]);
const marks = data.marks.map(p => p && [p[0] * spacing + margin, p[1] * spacing + margin]);
const shown = at.concat(marks).filter(Boolean);
// A loop, since spreading a long list into Math.max runs out of stack.
const most = (axis, sign) => shown.reduce((a, p) => Math.max(a, sign * p[axis]), 0);
function element(parent, name, attributes, text) {
  const made = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  if (text !== undefined) made.textContent = text;
  parent.appendChild(made);
  return made;
}
function pauli(x, z) {
  const power = (letter, e) => e === 1 ? letter : letter + "^" + e;
  if (x === 0 && z === 0) return "";
  if (x === z) return power("Y", x);
  return [[x, "X"], [z, "Z"]].filter(([e]) => e).map(([e, letter]) => power(letter, e)).join("*");
}
function show() {
  const result = propagate(data, errors), [x, z] = result.frames[step], view = byId("view");
  view.replaceChildren();
  // A detector can lie left of or above every qudit.
  const least = axis => shown.reduce((a, p) => Math.min(a, p[axis] - margin), 0);
  const left = least(0), top = least(1);
  const width = most(0, 1) + margin + 40 - left;
  const height = most(1, 1) + margin - top;
  view.setAttribute("width", width);
  view.setAttribute("height", height);
  view.setAttribute("viewBox", `${left} ${top} ${width} ${height}`);
  const gates = step < data.steps.length ? data.steps[step].gates : [];
  for (const g of gates)
    for (let i = 1; i < g.q.length; i++)
      element(view, "line", {x1: at[g.q[0]][0], y1: at[g.q[0]][1], x2: at[g.q[i]][0], y2: at[g.q[i]][1],
                             stroke: g.f === "noise" ? "#c0392b" : "#000"});
  at.forEach((p, i) => {
    if (!p) return;
    const [u, v] = p;
    const dot = element(view, "circle", {cx: u, cy: v, r: 9, fill: chosen === i ? "#ffd54a" : "#eee",
                                         stroke: "#888", "data-qudit": i, style: "cursor:pointer"});
    element(dot, "title", {}, "q" + i);
    element(view, "text", {x: u, y: v + 26, fill: "#888", "font-size": 9}, "q" + i);
    dot.addEventListener("click", () => { chosen = i; show(); });
  });
  for (const g of gates)
    g.q.forEach((qudit, i) => {
      const [u, v] = at[qudit], half = Math.max(11, 3.4 * g.l[i].length + 4);
      const group = element(view, "g", {"pointer-events": "none"});
      element(group, "rect", {x: u - half, y: v - 10, width: 2 * half, height: 20, rx: 3, stroke: "#000",
                              fill: g.f === "control" ? "#fff" : data.fill[g.f]});
      element(group, "text", {x: u, y: v + 4, fill: g.f === "measure" ? "#fff" : "#000"}, g.l[i]);
    });
  at.forEach((p, i) => {
    if (!p) return;
    const [u, v] = p;
    const text = pauli(x[i], z[i]);
    if (text) element(view, "text", {x: u, y: v - 15, fill: "#c0392b", "font-weight": "bold",
                                     class: "error", "data-error": i}, text);
  });
  // The detectors that the errors shift, those of one place together.
  const lit = new Map();
  result.detectors.forEach((value, i) => {
    if (!value || !marks[i]) return;
    const key = marks[i].join();
    if (!lit.has(key)) lit.set(key, []);
    lit.get(key).push(i);
  });
  for (const list of lit.values()) {
    const [u, v] = marks[list[0]];
    element(view, "circle", {cx: u, cy: v, r: 16, fill: "none", stroke: "#c0392b", "stroke-width": 3,
                             "pointer-events": "none", class: "lit", "data-detectors": list.join()});
    element(view, "text", {x: u + 20, y: v + 4, fill: "#c0392b", "text-anchor": "start"},
            list.map(i => "D" + i).join(","));
  }
  const layer = data.steps[step];
  byId("where").textContent = layer
    ? `Before layer ${step + 1} of ${data.steps.length}, tick ${layer.tick}`
      + (layer.parts > 1 ? ` (${layer.part}/${layer.parts})` : "")
    : `After the circuit, ${data.steps.length} layers`;
  byId("slider").value = step;
  byId("chosen").textContent = chosen === null ? "Click a qudit" : "q" + chosen;
  byId("put").disabled = chosen === null;
  const list = byId("errors");
  list.replaceChildren();
  errors.forEach((e, i) => {
    const item = document.createElement("li"), remove = document.createElement("button");
    item.textContent = `${pauli(e.x, e.z)} on q${e.qudit} before layer ${e.step + 1} `;
    remove.textContent = "remove";
    remove.addEventListener("click", () => { errors.splice(i, 1); show(); });
    item.appendChild(remove);
    list.appendChild(item);
  });
  const shifted = (values, letter) => values.map((v, i) => v ? `${letter}${i}:${v}` : "").filter(Boolean)
    .join(" ") || "none";
  byId("flips").textContent = shifted(result.flips, "rec ");
  byId("detectors").textContent = shifted(result.detectors, "D");
  byId("observables").textContent = shifted(result.observables, "L");
}
function go(to) { step = Math.max(0, Math.min(data.steps.length, to)); show(); }
byId("slider").max = data.steps.length;
byId("slider").addEventListener("input", e => go(Number(e.target.value)));
byId("back").addEventListener("click", () => go(step - 1));
byId("next").addEventListener("click", () => go(step + 1));
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") go(step - 1);
  if (e.key === "ArrowRight") go(step + 1);
});
byId("put").addEventListener("click", () => {
  // The text is read whole as a BigInt, since a Number would round one above 2^53.
  const q = BigInt(data.q);
  const read = id => {
    const text = byId(id).value.trim();
    const value = /^-?\d+$/.test(text) ? BigInt(text) : BigInt(Math.trunc(Number(text) || 0));
    return Number(((value % q) + q) % q);
  };
  const e = {step, qudit: chosen, x: read("x"), z: read("z")};
  if (e.x || e.z) errors.push(e);
  show();
});
byId("clear").addEventListener("click", () => { errors = []; show(); });
show();
"""

_STYLE = ("body{display:flex;flex-wrap:wrap;gap:16px;padding:12px}svg{font-family:monospace;font-size:11px;"
          "text-anchor:middle}#side{max-width:340px;font-size:14px}input[type=number]{width:5em}"
          "#slider{width:100%}ul{padding-left:18px}")

_BODY = """<div id="side">
<h3 id="where"></h3>
<button id="back">Back</button> <button id="next">Next</button>
<input type="range" id="slider" min="0" value="0">
<p>Error on <b id="chosen"></b><br>X^<input type="number" id="x" value="1"> Z^<input type="number" id="z" value="0">
<button id="put">Add before this layer</button></p>
<ul id="errors"></ul>
<button id="clear">Remove all errors</button>
<p>Shifted records: <span id="flips"></span><br>Detectors: <span id="detectors"></span><br>
Observables: <span id="observables"></span></p>
</div>
<svg id="view" xmlns="http://www.w3.org/2000/svg"></svg>
"""


def stepper_html(circuit: Circuit, coordinates=None, *, noise: bool = True, detector_coordinates=None) -> str:
    """
    A page to look at a circuit layer by layer with Pauli errors followed through it.

    The page does not edit the circuit.  The noise gates show where noise is: the reader chooses
    the errors.

    The page has no size limit of its own, since it draws one layer at a time.  A step carries the
    errors through the whole circuit, about 0.1 s for a distance 31 surface code of 31 rounds (380,000
    operations, a page of 21 MB).

    Args:
        circuit (Circuit): A circuit of Clifford gates.
        coordinates (mapping or sequence, optional): qudit -> (x, y, ...), as in `timeslice_svg`.
        noise (bool): Draw N1 and N2.  Defaults to True.
        detector_coordinates (mapping or sequence, optional): detector -> (x, y, ...) in the frame of
            `coordinates`, such as the detector_coords of sdim.stim_io.from_stim.  With both, the
            page rings the detectors that the errors shift at their places.

    Returns:
        str: The HTML text.  It loads nothing from the network.

    Raises:
        ValueError: For a gate that is not Clifford, or an operation on a qudit that the circuit
            does not have.
    """
    body = (f'{_BODY}<script>\n"use strict";\nconst data = {_json(_data(circuit, coordinates, noise, detector_coordinates))};'
            f'{_PROPAGATE}{_INTERFACE}</script>')
    return _page("Circuit, step by step", body, _STYLE)
