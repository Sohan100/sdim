"""
Errors on more than two detectors, written as products of errors on at most two.

A matching decoder needs errors that change at most two detectors. Stim makes them with
`decompose_errors=True`, and this module does the same at every prime q. The names here are not
public yet.

What a split error is. A line mechanism of a detector error model adds a * v to the detectors and
observables with probability pi, a being uniform on Z_q (see `DetectorErrorModel.to_lines`). Its
split is a list of parts w_1, ..., w_m with

    v = w_1 + ... + w_m mod q,

where each part touches at most two detectors and carries its own coefficients and observables.
The parts fire together, and they share the one factor a. So each part alone is a line mechanism
with the probability pi, and a decoder that treats the parts as independent errors has the right
law for each part and loses that they come together. `SplitModel` keeps what belongs together.

How the parts are chosen. The rule is Stim 1.16's at q = 2, with coefficients at q > 2. Let V be
the space spanned by the responses g_1, ..., g_s of one noise gate. Its lines are taken in the
order of their codes, c_1 + c_2 q + c_3 q**2 + ..., where the last non-zero c_j is 1.

1. Inside the gate. A line on one detector is kept. A line on two detectors is kept unless V
   holds a line on one of them alone (V then holds both alone). Any other line is written with
   the lines on one detector for every detector that has one. The detectors left must be covered
   by one kept pair, or by two disjoint ones. At q > 2 they may also be covered by a chain of
   pairs, where two parts share a detector: (1, 1, 1) at q = 3 has no pair that cancels alone.
2. Over the whole model, for a line that step 1 leaves on three detectors or more. The lowest
   detector is cancelled together with the next one that a known part of the model joins to it, or
   alone, and so on, and the observables must agree. At q > 2 chains are tried after that.
3. With one new part. Known pairs, then known single detectors, are taken greedily, and at most
   two detectors may be left. They make the new part. `remnant_edges=False` switches this off
   (Stim's `block_decomposition_from_introducing_remnant_edges`).
4. If nothing fits, `split_circuit` raises a ValueError, or keeps the line whole with
   `ignore_failures=True` (Stim's `ignore_decomposition_failures`).

The parts always add up to the line. Stim's do not when a noise gate holds an error that no
detector sees and an observable does: it writes `D0 D1 D2 L0` as `D0 ^ D1 ^ D2`. Here the last
part then takes what is missing, `D0 ^ D1 ^ D2 L0`. A model with such a line can differ from Stim's
in other lines too. Step 2 then knows other parts, so it can split another line in another way, and
with `remnant_edges=False` it can find no split for a line that Stim splits. An error that only
observables see is a line as well, so a part can hold an observable and no detector.

Copyright 2021 Google LLC, Apache License 2.0, modified. The stages and their order follow the
error analyzer of Stim 1.16.0 (`src/stim/simulators/error_analyzer.cc`) and are written anew here
for every prime q. THIRD_PARTY_NOTICES.txt names the functions and has the license.

Large q. The lines of a gate number (q**s - 1) / (q - 1), so the split above has a limit,
`max_lines`. `generators=True` takes one line per basis vector of each gate instead, with the
probability of the gate, as `DetectorErrorModel.to_generator_lines` does. The basis prefers vectors
on one or two detectors, so most lines need no split, and steps 2 to 4 split the others. The size
does not depend on q. The result is an approximation for a gate with two or more generators, and the
model is marked `approximate`: the basis vectors of one gate become independent errors. That is not
the law of the lines. For a depolarizing gate on two qudits with p = 0.01 that reaches two detectors
at q = 5, both fire with probability 0.00006 in this form and 0.0064 in the lines.

A finished model against the circuit. `split_model` reads the generators of a finished model,
which leaves out the responses that are zero. Which of the X and Z faults a generator came from
is then unknown for a gate with one or three of them left out, and so is their order. Two choices
that step 1 finds equally good can then fall the other way, and the parts can come in another
order. `split_circuit` has the order and gives Stim's choice.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from . import _backend
from ._observable_sums import one_added_up

# The most lines that one noise gate may have, (q**s - 1) / (q - 1) for s responses.
MAX_LINES_PER_MECHANISM = 4096
# The most steps of the search over the whole model for one line at q > 2.
_SEARCH_STEPS = 100_000
_END = 2 ** 63 - 1       # stands for "^" where targets are compared: after every target


@dataclass(eq=False)
class SplitModel:
    """
    Line mechanisms with their split into parts.

    Error i has the parts error_ptr[i]:error_ptr[i + 1], and part j the entries
    part_ptr[j]:part_ptr[j + 1] of `target` and `value`. Targets are numbered as in
    `DetectorErrorModel`: detectors first, then num_detectors + k for observable k. Error i fires
    with probability `probability[i]` and then adds a times the sum of its parts, a uniform on
    Z_q. At q = 2 that is a flip with half that probability. Equal splits are merged into one
    error, and one line can have several errors with different splits.
    """
    dimension: int
    num_detectors: int
    num_observables: int
    probability: np.ndarray
    error_ptr: np.ndarray
    part_ptr: np.ndarray
    target: np.ndarray
    value: np.ndarray
    num_unsplit: int = 0         # errors kept whole on three detectors or more
    approximate: bool = False    # a table gate was replaced by its first-order lines

    @property
    def num_errors(self) -> int:
        """Number of errors."""
        return len(self.probability)

    def errors(self) -> list:
        """[(probability, [part, ...])], a part being a tuple of (target, value) pairs."""
        entries = list(zip(self.target.tolist(), self.value.tolist()))
        ptr = self.part_ptr.tolist()
        parts = [tuple(entries[a:b]) for a, b in zip(ptr[:-1], ptr[1:])]
        ends = self.error_ptr.tolist()
        return [(p, parts[a:b]) for p, a, b in zip(self.probability.tolist(), ends[:-1], ends[1:])]

    def to_text(self) -> str:
        """
        The model as text, sorted by targets.

        At q = 2 this is Stim's format, `error(p) D0 D1 ^ D2 L0`, with p the flip probability. At
        q > 2 it is sdim's `ERROR(pi) D0=1 D1=2 ^ D3=1 L0=2`. There, `^` separates parts of one
        generator, which share one random factor, while `|` in sdim's files separates generators,
        which have independent factors.
        """
        nd, no, q = self.num_detectors, self.num_observables, self.dimension
        rows = sorted((_order_key(parts), p, parts) for p, parts in self.errors())
        seen = np.zeros(nd + no, dtype=bool)
        seen[self.target] = True
        if q == 2:
            names = [f"D{t}" for t in range(nd)] + [f"L{k}" for k in range(no)]
            out = [f"error({p / 2!r}) " + " ^ ".join([" ".join([names[t] for t, _ in part]) for part in parts])
                   for _, p, parts in rows]
            out += [f"detector D{t}" for t in range(nd) if not seen[t]]
            out += [f"logical_observable L{k}" for k in range(no) if not seen[nd + k]]
        else:
            out = [f"DIMENSION {q}", f"DETECTORS {nd}", f"OBSERVABLES {no}"]
            if self.approximate:
                out.append("APPROXIMATE")
            names = [f"D{t}=" for t in range(nd)] + [f"L{k}=" for k in range(no)]
            out += [f"ERROR({p!r}) " + " ^ ".join([" ".join([names[t] + str(v) for t, v in part]) for part in parts])
                    for _, p, parts in rows]
        return "\n".join(out) + "\n"


def _order_key(parts) -> tuple:
    """Stim's order of errors: by the targets in turn, `^` after every target. Ties by the values."""
    targets, values = [], []
    for j, part in enumerate(parts):
        if j:
            targets.append(_END)
        targets += [t for t, _ in part]
        values += [v for _, v in part]
    return tuple(targets), tuple(values)


# ---------------------------------------------------------------------------------------------
# From a circuit or a model to generators
# ---------------------------------------------------------------------------------------------

@dataclass
class _Input:
    """
    The noise gates as the kernels take them. Gate i has the generators gen_ptr[i]:gen_ptr[i + 1],
    in the order of step 1, and each of its lines has probability line_prob[i]. A gate with
    code_ptr[i] < code_ptr[i + 1] has the probabilities code_prob[code_ptr[i]:code_ptr[i + 1]]
    instead, one per line in the order of their codes, and 0 leaves a line out.
    """
    dimension: int
    num_detectors: int
    num_observables: int
    gen_ptr: np.ndarray
    ent_ptr: np.ndarray
    target: np.ndarray
    value: np.ndarray
    line_prob: np.ndarray
    code_ptr: np.ndarray
    code_prob: np.ndarray
    approximate: bool = False


# The probes of a gate in the order of step 1. sdim lists the responses to X and then Z on each
# qudit. Stim lists Z before X in its depolarizing channels, X before Z in PAULI_CHANNEL_1, and the
# second qubit before the first in PAULI_CHANNEL_2.
_ORDER = {0: (1, 0), 3: (1, 0, 3, 2), 4: (0, 1), 5: (2, 3, 0, 1)}


def _num_lines(q: int, k: int) -> int:
    return (q ** k - 1) // (q - 1)


def _check_lines(q: int, k: int, max_lines: int) -> None:
    if _num_lines(q, k) > max_lines:
        raise ValueError(f"a noise gate with {k} generators has {_num_lines(q, k)} lines at q = {q}, above "
                         f"max_lines = {max_lines}. The generator form, generators=True, takes one line per "
                         "basis vector, so its size does not grow with q")


def _code_of(coefficients, q: int) -> int:
    """The position among the codes, in increasing order, of the line that `coefficients` spans."""
    top = max(j for j, c in enumerate(coefficients) if c)
    inv = pow(coefficients[top], -1, q)
    low = 0
    for c in reversed(coefficients[:top]):
        low = low * q + c * inv % q
    return _num_lines(q, top) + low


def _xyz_split(x: float, y: float, z: float):
    """
    Independent flips (X, Y, Z) with the law of the disjoint ones, or None where there are none.

    The channel has three Fourier values F_P = 1 - 2 (the probability of a Pauli that anticommutes
    with P). A flip Q with probability r multiplies F_P by 1 - 2 r for each P that anticommutes with
    Q, so 1 - 2 r = sqrt(F_P F_R / F_Q) for the other two Paulis P and R. The square roots are taken
    first, one per value, which gives the last bit of Stim's probabilities.

    One case differs. A channel with one rate 0 and the other two above 0 has no exact split. Where
    those two are below about 1e-6, Stim takes a numerical solution. The result here is then often
    None, so the caller asks for `approximate=True`, or it differs from Stim's in the late digits.
    """
    others = ((y, z), (x, z), (x, y))
    fourier = [1 - 2 * p - 2 * r for p, r in others]
    if min(fourier) <= 0 or any(p + r >= 0.5 for p, r in others):
        return None
    roots = [math.sqrt(value) for value in fourier]
    flips = [0.5 - 0.5 * (roots[k - 1] * roots[k - 2] / roots[k]) for k in range(3)]
    return None if min(flips) < -1e-15 else [max(r, 0.0) for r in flips]


def _table_probabilities(table, order, vectors, q: int, approximate: bool) -> tuple:
    """(probability of every line of a table gate, whether they are first-order), see `_Input`."""
    probs, rows = table.probabilities.tolist(), table.coefficients.tolist()
    out = [0.0] * _num_lines(q, len(order))
    if q == 2 and len(order) == 2:
        flips = {(1, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}
        for p, row in zip(probs, rows):
            flips[tuple(row)] += p
        exact = _xyz_split(flips[1, 0], flips[1, 1], flips[0, 1])
        if exact is not None:
            for p, row in zip(exact, ((1, 0), (1, 1), (0, 1))):
                out[_code_of([row[j] for j in order], q)] = 2 * p
            return out, False
    if not approximate:
        raise ValueError("a general Pauli channel has no exact split into independent lines. Pass "
                         "approximate=True for first-order lines")
    # Rows whose shifts span one line are disjoint, so their probabilities add.
    total: dict = {}
    for p, row in zip(probs, rows):
        shift: dict = {}
        for c, vector in zip(row, vectors):
            for t, v in vector.items():
                shift[t] = (shift.get(t, 0) + c * v) % q
        items = sorted((t, v) for t, v in shift.items() if v)
        if not items:
            continue
        inv = pow(items[0][1], -1, q)
        key = tuple((t, v * inv % q) for t, v in items)
        code = _code_of([row[j] for j in order], q)
        old = total.get(key)
        total[key] = (p, code) if old is None else (old[0] + p, min(old[1], code))
    for p, code in total.values():
        out[code] = min(1.0, p * q / (q - 1))
    return out, True


def _assemble(q, nd, no, gates, max_lines, approximate) -> _Input:
    """`_Input` from (generators in order, line probability, probabilities per line or None) per gate."""
    gen_ptr, ent_ptr, tgt, val, prob, code_ptr, codes = [0], [0], [], [], [], [0], []
    for generators, p, per_line in gates:
        _check_lines(q, len(generators), max_lines)
        for g in generators:
            for t, v in sorted(g.items()):
                tgt.append(t)
                val.append(v)
            ent_ptr.append(len(tgt))
        gen_ptr.append(len(ent_ptr) - 1)
        prob.append(p)
        if per_line is not None:
            codes += per_line
        code_ptr.append(len(codes))
    i64 = np.int64
    return _Input(q, nd, no, np.array(gen_ptr, i64), np.array(ent_ptr, i64), np.array(tgt, i64), np.array(val, i64),
                  np.array(prob, np.float64), np.array(code_ptr, i64), np.array(codes, np.float64), approximate)


def _input_of_circuit(circuit, max_lines: int, approximate: bool) -> _Input:
    """The noise gates of a circuit, with their responses in the order of step 1."""
    from .dem import _compile, _is_prime, line_probability

    q = int(circuit.dimension)
    if not _is_prime(q):
        raise ValueError(f"the split needs a prime dimension, not {q}")
    c = _compile(circuit)
    nd, no = int(c.num_detectors), int(c.num_observables)
    codes = np.asarray(c.codes, dtype=np.int64)
    if q < 2 ** 31 and not np.isin(codes, (4, 5)).any():
        return _input_of_arrays(c, codes, q, nd, no, max_lines)
    start, ptr, tgt, val = c.probe_start.tolist(), c.ptr.tolist(), c.tgt.tolist(), c.val.tolist()
    gates, first_order = [], False
    for i, code in enumerate(codes.tolist()):
        if not c.prob[i] > 0.0:
            continue
        probes = [dict(zip(tgt[ptr[k]:ptr[k + 1]], val[ptr[k]:ptr[k + 1]])) for k in range(start[i], start[i + 1])]
        order = _ORDER.get(code, range(len(probes)))
        if c.tables[i] is not None:
            _check_lines(q, len(probes), max_lines)
            per_line, rough = _table_probabilities(c.tables[i], order, probes, q, approximate)
            first_order |= rough
            if any(probes):
                gates.append(([probes[j] for j in order], 0.0, per_line))
            continue
        generators = [probes[j] for j in order if probes[j]]
        if generators:
            gates.append((generators, line_probability(c.pi[i], q, len(generators)), None))
    return _assemble(q, nd, no, gates, max_lines, first_order)


def _input_of_arrays(c, codes, q: int, nd: int, no: int, max_lines: int) -> _Input:
    """`_input_of_circuit` for a circuit without table gates, from the arrays of the compiled responses."""
    from .dem import _segments, line_probability

    start, ptr = c.probe_start, c.ptr
    n_probes = len(ptr) - 1
    order = np.arange(n_probes, dtype=np.int64)
    swap = np.concatenate([start[:-1][(codes == 0) | (codes == 3)], start[:-1][codes == 3] + 2])
    order[swap], order[swap + 1] = swap + 1, swap
    gate = np.repeat(np.arange(len(codes), dtype=np.int64), np.diff(start))
    sizes = np.diff(ptr)
    keep = (sizes[order] > 0) & (np.asarray(c.prob, dtype=np.float64) > 0.0)[gate]
    order, gate = order[keep], gate[keep]
    kept, ranks = np.unique(gate, return_counts=True)
    for k in np.unique(ranks).tolist():
        _check_lines(q, k, max_lines)
    gen_ptr = np.concatenate([[0], np.cumsum(ranks)]).astype(np.int64)
    ent_ptr = np.concatenate([[0], np.cumsum(sizes[order])]).astype(np.int64)
    take = _segments(ptr[order], sizes[order])
    pairs, which = np.unique(np.stack([np.asarray(c.pi, dtype=np.float64)[kept], ranks.astype(np.float64)]),
                             axis=1, return_inverse=True)
    values = np.array([line_probability(p, q, int(k)) for p, k in pairs.T.tolist()], dtype=np.float64)
    return _Input(q, nd, no, gen_ptr, ent_ptr, c.tgt[take].astype(np.int64), c.val[take].astype(np.int64),
                  values[which.reshape(-1)] if len(kept) else np.zeros(0), np.zeros(len(kept) + 1, dtype=np.int64),
                  np.zeros(0))


def _check_probabilities(dem) -> None:
    for i, mech in enumerate(dem.mechanisms):
        values = [mech.probability] if mech.table is None else mech.table.probabilities.tolist()
        for p in values:
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"mechanism {i} has the probability {p}, which is not in [0, 1]")


def _input_of_model(dem, max_lines: int, approximate: bool) -> _Input:
    """The mechanisms of a finished model. Generators 1 and 2, and 3 and 4, change places (see the module docstring)."""
    from .dem import _is_prime, line_probability

    q, nd, no = int(dem.dimension), int(dem.num_detectors), int(dem.num_observables)
    if not _is_prime(q):
        raise ValueError(f"the split needs a prime dimension, not {q}")
    gates, first_order = [], bool(dem.approximate)
    _check_probabilities(dem)
    for mech in dem.mechanisms:
        probes = [{int(t): int(v) % q for t, v in g.items() if int(v) % q} for g in mech.generators]
        if any(not 0 <= t < nd + no for g in probes for t in g):
            raise ValueError("a mechanism has a target outside the model")
        if mech.table is not None:
            order = _ORDER[4 if len(probes) == 2 else 5]
            _check_lines(q, len(probes), max_lines)
            per_line, rough = _table_probabilities(mech.table, order, probes, q, approximate)
            first_order |= rough
            if any(probes):
                gates.append(([probes[j] for j in order], 0.0, per_line))
            continue
        generators = [g for g in probes if g]
        if not generators or mech.probability == 0.0:
            continue
        for j in range(0, len(generators) - 1, 2):
            generators[j], generators[j + 1] = generators[j + 1], generators[j]
        gates.append((generators, line_probability(mech.probability, q, len(generators)), None))
    return _assemble(q, nd, no, gates, max_lines, first_order)


def _input_of_generators(dem, approximate: bool) -> _Input:
    """One line per basis vector of each mechanism, each a gate of its own."""
    _check_probabilities(dem)
    lines = dem.to_generator_lines(approximate=approximate)
    inp = _input_of_model(lines, 1, False)
    inp.approximate = bool(dem.approximate) or any(m.table is not None or m.rank > 1 for m in dem.mechanisms)
    return inp


# ---------------------------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------------------------

def split_circuit(circuit, *, remnant_edges: bool = True, ignore_failures: bool = False, approximate: bool = False,
                  max_lines: int = MAX_LINES_PER_MECHANISM, generators: bool = False) -> SplitModel:
    """
    The lines of a circuit's detector error model, each split into parts on at most two detectors.

    Args:
        circuit (Circuit): A circuit that `DetectorErrorModel.from_circuit` takes, at a prime q.
        remnant_edges (bool): Allow step 3 of the rule in the module docstring.
        ignore_failures (bool): Keep a line that has no split whole instead of raising.
        approximate (bool): Replace a gate with a general Pauli channel by its first-order lines,
            as `DetectorErrorModel.to_lines(approximate=True)` does. A one-qubit channel that is
            a product of independent X, Y and Z flips is split exactly and needs no permission.
        max_lines (int): The most lines of one noise gate. A gate has (q**s - 1) / (q - 1) of
            them for s responses, so the cost grows with q.
        generators (bool): Split one line per basis vector of each gate, at a cost that does not
            depend on q (see "Large q" in the module docstring).

    Raises:
        ValueError: If a line has no split and `ignore_failures` is False, a gate has more than
            `max_lines` lines, or the circuit has a general Pauli channel and `approximate` is
            False. Also as `DetectorErrorModel.from_circuit`.
    """
    circuit = one_added_up(circuit)
    if generators:
        from .dem import DetectorErrorModel

        inp = _input_of_generators(DetectorErrorModel.from_circuit(circuit), approximate)
    else:
        inp = _input_of_circuit(circuit, max_lines, approximate)
    return _split(inp, remnant_edges, ignore_failures)


def split_model(dem, *, remnant_edges: bool = True, ignore_failures: bool = False, approximate: bool = False,
                max_lines: int = MAX_LINES_PER_MECHANISM, generators: bool = False) -> SplitModel:
    """
    `split_circuit` for a finished `DetectorErrorModel`, such as one read from a file.

    The parts can differ from those of `split_circuit` where several choices are equally good (see
    the module docstring). Both add up to the same lines.
    """
    inp = _input_of_generators(dem, approximate) if generators else _input_of_model(dem, max_lines, approximate)
    return _split(inp, remnant_edges, ignore_failures)


def _split(inp: _Input, remnant: bool, ignore: bool) -> SplitModel:
    native = _backend._native()
    kernel = getattr(native, "graphlike_split", None) if native is not None and inp.dimension < 2 ** 31 else None
    if kernel is not None:
        out = kernel(inp.dimension, inp.num_detectors, inp.gen_ptr, inp.ent_ptr, inp.target, inp.value, inp.line_prob,
                     inp.code_ptr, inp.code_prob, bool(remnant), _SEARCH_STEPS)
    else:
        out = _split_python(inp, bool(remnant))
    prob, error_ptr, part_ptr, tgt, val, unsplit = out
    model = SplitModel(inp.dimension, inp.num_detectors, inp.num_observables, prob, error_ptr, part_ptr, tgt, val,
                       len(unsplit), inp.approximate)
    if len(unsplit) and not ignore:
        nd = inp.num_detectors
        part = tuple(zip(*(a[part_ptr[unsplit[0]]:part_ptr[unsplit[0] + 1]].tolist() for a in (tgt, val))))
        name = " ".join([(f"D{t}" if t < nd else f"L{t - nd}") + ("" if inp.dimension == 2 else f"={v}")
                         for t, v in part])
        raise ValueError(f"{len(unsplit)} errors have no split into parts on at most two detectors. The first is "
                         f"{name}. Pass ignore_failures=True to keep them whole")
    return model


def _scaled(vector, c: int, q: int) -> tuple:
    return tuple((t, v * c % q) for t, v in vector)


def _combined(vector, c: int, other, q: int) -> tuple:
    """vector - c * other mod q, by increasing target."""
    out = dict(vector)
    for t, v in other:
        out[t] = (out.get(t, 0) - c * v) % q
    return tuple(sorted((t, v) for t, v in out.items() if v))


def _parts_in_gate(generators, q: int, nd: int) -> list:
    """Step 1: the parts of every line of one gate, in the order of the codes ([] for a zero line)."""
    lines = []
    span = [{}]                 # every combination of the generators before the leading one, by code
    for g in generators:
        for low in span:
            v = dict(low)
            for t, x in g:
                v[t] = (v.get(t, 0) + x) % q
            lines.append(tuple(sorted((t, x) for t, x in v.items() if x)))
        if len(lines) < _num_lines(q, len(generators)):
            grown = []
            for c in range(q):
                for low in span:
                    v = dict(low)
                    for t, x in g:
                        v[t] = (v.get(t, 0) + c * x) % q
                    grown.append(v)
            span = grown
    dets = [tuple(t for t, _ in v if t < nd) for v in lines]
    single: dict = {}
    for k, d in enumerate(dets):
        if len(d) == 1:
            single.setdefault(d[0], k)
    pairs = [k for k, d in enumerate(dets) if len(d) == 2 and not (d[0] in single and d[1] in single)]
    kept = set(pairs)
    joined: dict = {}
    for k in pairs:
        joined.setdefault(dets[k], k)

    def fits(value, k):
        """The multiple of the pair k that cancels both of its detectors in `value`, or 0."""
        (a, x), (b, y) = lines[k][:2]
        if a not in value or b not in value:
            return 0
        c = value[a] * pow(x, -1, q) % q
        return c if c * y % q == value[b] else 0

    out = []
    for k, v in enumerate(lines):
        if len(dets[k]) < 2 or k in kept:
            out.append([v] if v else [])
            continue
        value = {t: x for t, x in v if t < nd and t not in single}
        found = [] if not value else None
        if found is None and len(value) == 2:
            for a in pairs:
                c = fits(value, a)
                if c:
                    found = [_scaled(lines[a], c, q)]
                    break
        if found is None and len(value) == 4:
            # The four can be halved in three ways. The first pair on each half stands for it, and the
            # way whose earlier pair comes first wins.
            t0, *others = sorted(value)
            ways = []
            for mate in others:
                low = next((k for k in pairs if dets[k] == (t0, mate) and fits(value, k)), None)
                rest = tuple(t for t in others if t != mate)
                high = next((k for k in pairs if dets[k] == rest and fits(value, k)), None)
                if low is not None and high is not None:
                    ways.append((min(low, high), low, high))
            if ways:
                found = [_scaled(lines[k], fits(value, k), q) for k in min(ways)[1:]]
        if found is None and q > 2:
            found = []
            left = dict(value)
            while left:
                first = min(left)
                mate = next((b for b in sorted(left) if b != first and (first, b) in joined), None)
                if mate is None:
                    found = None
                    break
                w = lines[joined[first, mate]]
                c = left.pop(first) * pow(w[0][1], -1, q) % q
                found.append(_scaled(w, c, q))
                left[mate] = (left[mate] - c * w[1][1]) % q
                if not left[mate]:
                    del left[mate]
        if found is None:
            out.append([v])
            continue
        for code, t, x in sorted((single[t], t, x) for t, x in v if t in single):
            found.append(_scaled(lines[code], x * pow(lines[code][0][1], -1, q) % q, q))
        rest = v
        for w in found:
            rest = _combined(rest, 1, w, q)
        if rest:                # observables that Stim loses (see the module docstring)
            found[-1] = _combined(found[-1], q - 1, rest, q)
        out.append(found)
    return out


def _num_dets(part, nd: int) -> int:
    return sum(1 for t, _ in part if t < nd)


class _Known:
    """The parts of a model on one or two detectors, scaled so that the first coefficient is 1."""

    def __init__(self, errors, q: int, nd: int):
        self.q, self.nd = q, nd
        self.single: dict = {}      # detector -> part
        self.pair: dict = {}        # (detector, detector) -> {coefficient of the second: part}
        best: dict = {}
        for parts in errors:
            order = None
            for w in parts:
                n = _num_dets(w, nd)
                if not 1 <= n <= 2:
                    continue
                w = _scaled(w, pow(w[0][1], -1, q), q)
                at = (w[0][0],) if n == 1 else (w[0][0], w[1][0], w[1][1])
                if order is None:
                    order = _order_key(parts)
                # The last in Stim's order wins, and the last part within an error.
                if at in best and order < best[at]:
                    continue
                best[at] = order
                if n == 1:
                    self.single[at[0]] = w
                else:
                    self.pair.setdefault(at[:2], {})[at[2]] = w
        self.pair = {k: dict(sorted(v.items())) for k, v in self.pair.items()}

    def _first_parts(self, vector, chains: bool):
        """The known parts that can cancel the lowest detector of `vector`, in the order of step 2."""
        (a, x), *others = [(t, v) for t, v in vector if t < self.nd]
        for b, y in others:
            known = self.pair.get((a, b), {})
            exact = y * pow(x, -1, self.q) % self.q
            if chains:
                yield from known.values()
            elif exact in known:
                yield known[exact]
        if a in self.single:
            yield self.single[a]

    def search(self, vector, chains: bool, steps: int):
        """Step 2: parts that add up to `vector`, observables included, or None after `steps` vectors."""
        parts: list = []
        open_: list = []            # per part taken: the vector before it, and the parts still to try
        while True:
            if not vector:
                return parts
            if _num_dets(vector, self.nd):
                steps -= 1
                if steps >= 0:
                    open_.append((vector, self._first_parts(vector, chains)))
            # Back to the last vector that has a part left to try.
            while open_:
                del parts[len(open_) - 1:]
                before, untried = open_[-1]
                w = next(untried, None)
                if w is not None:
                    break
                open_.pop()
            else:
                return None
            x = before[0][1]
            parts.append(_scaled(w, x, self.q))
            vector = _combined(before, x, w, self.q)

    def with_remnant(self, vector):
        """Step 3: known parts and one new one, or None."""
        q, nd = self.q, self.nd
        open_ = [(t, x) for t, x in vector if t < nd]
        lone, out = [], []
        while open_:
            # The first entry leaves with the first of the others that a known pair joins to it.
            (a, x), *open_ = open_
            for at, (b, y) in enumerate(open_):
                w = self.pair.get((a, b), {}).get(y * pow(x, -1, q) % q)
                if w is not None:
                    del open_[at]
                    out.append(_scaled(w, x, q))
                    break
            else:
                lone.append((a, x))
        if sum(a not in self.single for a, _ in lone) > 2:
            return None
        out += [_scaled(self.single[a], x, q) for a, x in lone if a in self.single]
        rest = vector               # what the known parts leave is the new part
        for w in out:
            rest = _combined(rest, 1, w, q)
        return out + ([rest] if rest else [])


def _split_python(inp: _Input, remnant: bool) -> tuple:
    """
    The split in plain Python, the reference for the native kernel `graphlike_split`.

    Returns (probability, error_ptr, part_ptr, target, value, unsplit), unsplit holding the index
    of every part on three detectors or more.
    """
    from .dem import _merge_pair

    q, nd = inp.dimension, inp.num_detectors
    gen_ptr, ent_ptr = inp.gen_ptr.tolist(), inp.ent_ptr.tolist()
    entries = list(zip(inp.target.tolist(), inp.value.tolist()))
    code_ptr, code_prob, line_prob = inp.code_ptr.tolist(), inp.code_prob.tolist(), inp.line_prob.tolist()
    errors: dict = {}

    def add(parts, p):
        inv = pow(parts[0][0][1], -1, q)
        key = tuple(parts) if inv == 1 else tuple([_scaled(w, inv, q) for w in parts])
        old = errors.get(key)
        errors[key] = p if old is None else _merge_pair(old, p)

    for i in range(len(gen_ptr) - 1):
        gens = [entries[ent_ptr[g]:ent_ptr[g + 1]] for g in range(gen_ptr[i], gen_ptr[i + 1])]
        for k, parts in enumerate(_parts_in_gate(gens, q, nd)):
            p = code_prob[code_ptr[i] + k] if code_ptr[i] < code_ptr[i + 1] else line_prob[i]
            if parts and p > 0.0:
                add(parts, p)
    large = [key for key in errors if any(_num_dets(w, nd) > 2 for w in key)]
    if large:
        known = _Known(errors, q, nd)
        new = []
        for key in large:
            parts = []
            for w in key:
                found = known.search(w, False, _SEARCH_STEPS)
                if found is None and q > 2:
                    found = known.search(w, True, _SEARCH_STEPS)
                if found is None and remnant and _num_dets(w, nd) > 2:
                    found = known.with_remnant(w)
                parts += [w] if found is None else found
            new.append((parts, errors[key]))
        for key in large:
            del errors[key]
        for parts, p in new:
            add(parts, p)
    prob, error_ptr, part_ptr, tgt, val, unsplit = [], [0], [0], [], [], []
    for key, p in errors.items():
        prob.append(p)
        for w in key:
            if _num_dets(w, nd) > 2:
                unsplit.append(len(part_ptr) - 1)
            tgt += [t for t, _ in w]
            val += [v for _, v in w]
            part_ptr.append(len(tgt))
        error_ptr.append(len(part_ptr) - 1)
    i64 = np.int64
    return (np.array(prob, np.float64), np.array(error_ptr, i64), np.array(part_ptr, i64), np.array(tgt, i64),
            np.array(val, i64), np.array(unsplit, i64))


# ---------------------------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------------------------

_ERROR = re.compile(r"(?:error(?:\[[^\]]*\])?|ERROR)\(([^)]*)\)\s*(.*)")
_TARGET = re.compile(r"([DL])(0|[1-9][0-9]*)(?:=([0-9]+))?")


def read_split_text(text: str) -> SplitModel:
    """
    Reads the text of `SplitModel.to_text`, with every `^` kept.

    A text whose first statement is `DIMENSION q` is sdim's form, with `D0=1` targets and line
    probabilities. Any other text is Stim's at q = 2, without `repeat` and `shift_detectors`
    (`stim.DetectorErrorModel.flattened()` removes both). A target that occurs twice in a part
    cancels, or adds up at q > 2. Equal errors stay apart, as Stim keeps them.
    """
    lines = [(n, s.split("#", 1)[0].strip()) for n, s in enumerate(text.splitlines(), 1)]
    lines = [(n, s) for n, s in lines if s]
    q, nd, no, approximate = 2, 0, 0, False
    qudit = bool(lines) and lines[0][1].split()[0] == "DIMENSION"
    errors = []

    def refuse(n, why):
        raise ValueError(f"line {n}: {why}")

    def number(n, digits):
        if len(digits.lstrip("0")) > 19 or int(digits) >= 2 ** 63:
            refuse(n, f"the number {digits[:30]} does not fit in 64 bits")
        return int(digits)

    for n, line in lines:
        words = line.split()
        if qudit and words[0] in ("DIMENSION", "DETECTORS", "OBSERVABLES"):
            if len(words) != 2 or not (words[1].isascii() and words[1].isdigit()):
                refuse(n, f"{words[0]} needs one number")
            count = number(n, words[1])
            if words[0] == "DIMENSION":
                q = count
            elif words[0] == "DETECTORS":
                nd = count
            else:
                no = count
            continue
        if qudit and line == "APPROXIMATE":
            approximate = True
            continue
        if not qudit and words[0].startswith(("detector", "logical_observable")):
            for word in words[1:]:
                found = _TARGET.fullmatch(word)
                if found and found[1] == "D":
                    nd = max(nd, number(n, found[2]) + 1)
                elif found:
                    no = max(no, number(n, found[2]) + 1)
            continue
        found = _ERROR.fullmatch(line)
        if found is None:
            refuse(n, f"cannot read {line[:60]!r}")
        try:
            p = float(found[1])
        except ValueError:
            refuse(n, f"bad probability {found[1]!r}")
        if not 0.0 <= p <= 1.0:
            refuse(n, f"probability {found[1]} is not in [0, 1]")
        if not qudit and p > 0.5:
            refuse(n, f"a flip with probability {found[1]} is not a line mechanism (it needs p <= 1/2)")
        parts: list = [{}]
        for word in found[2].split():
            if word == "^":
                parts.append({})
                continue
            target = _TARGET.fullmatch(word)
            if target is None or (target[3] is None) == qudit:
                refuse(n, f"bad target {word!r}")
            key, v = (target[1], number(n, target[2])), number(n, target[3]) if qudit else 1
            if qudit and key[1] >= (nd if key[0] == "D" else no):
                refuse(n, f"target {word!r} is outside the model")
            parts[-1][key] = (parts[-1].get(key, 0) + v) % q
            if key[0] == "D":
                nd = max(nd, key[1] + 1)
            else:
                no = max(no, key[1] + 1)
        parts = [{k: v for k, v in w.items() if v} for w in parts]
        if len(parts) > 1 and not all(parts):
            refuse(n, "an empty part next to ^")
        if parts[0]:
            errors.append((p if qudit else 2 * p, parts))
    if qudit:
        from .dem import _is_prime

        if not _is_prime(q):
            raise ValueError(f"DIMENSION {q} is not a prime")
    if nd + no >= 2 ** 63:
        raise ValueError(f"{nd} detectors and {no} observables do not fit in 64 bits")
    prob, error_ptr, part_ptr, tgt, val, unsplit = [], [0], [0], [], [], 0
    for p, parts in errors:
        prob.append(p)
        for w in parts:
            items = sorted((i if kind == "D" else nd + i, v) for (kind, i), v in w.items())
            unsplit += _num_dets(items, nd) > 2
            tgt += [t for t, _ in items]
            val += [v for _, v in items]
            part_ptr.append(len(tgt))
        error_ptr.append(len(part_ptr) - 1)
    i64 = np.int64
    return SplitModel(q, nd, no, np.array(prob, np.float64), np.array(error_ptr, i64), np.array(part_ptr, i64),
                      np.array(tgt, i64), np.array(val, i64), unsplit, approximate)
