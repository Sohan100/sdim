"""
Shortest undetectable logical errors of a detector error model, at every prime q.

An error here is one mechanism of the model applying one of its nonzero effects.  A set of errors
is logical when its detector values sum to zero mod q and its observable values do not.  The size
of a set is the number of errors in it, so X and X^2 of one mechanism are one error each, and a
set never holds both.  At q = 2 this is Stim's definition.  A table mechanism counts every nonzero
multiple of a listed row as one error.

`shortest_graphlike_error` only uses errors that flip at most two detectors.  `shortest_error`
uses all of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ._lazy_jit import _kernel
from .dem import DetectorErrorModel

__all__ = ["ModelError", "ErrorSet", "shortest_graphlike_error", "shortest_error"]


@dataclass(frozen=True)
class ModelError:
    """
    One error of a shortest set.

    Attributes:
        mechanism (int): Index into `model.mechanisms`.
        coefficients (tuple[int, ...]): The multiple of each generator of the mechanism.
        detectors (dict[int, int]): Value added to each flipped detector, mod q.
        observables (dict[int, int]): Value added to each flipped observable, mod q.
        probability (float): Firing probability of the mechanism.
        source (str): The noise gate(s) the mechanism came from.
    """

    mechanism: int
    coefficients: tuple
    detectors: dict
    observables: dict
    probability: float
    source: str

    def __str__(self) -> str:
        flips = [f"D{d}+={v}" for d, v in sorted(self.detectors.items())]
        flips += [f"L{k}+={v}" for k, v in sorted(self.observables.items())]
        text = f"mechanism {self.mechanism} {list(self.coefficients)}: {' '.join(flips)}"
        return f"{text}  ({self.source}, p={self.probability:g})" if self.source else f"{text}  (p={self.probability:g})"


class ErrorSet(list):
    """A list of `ModelError`, printed one error per line."""

    def __str__(self) -> str:
        return "\n".join(map(str, self))


# ----------------------------------------------------------------- the elements of a mechanism


def _rref(rows: list, width: int, q: int) -> tuple:
    """Reduced row echelon form of `rows` (lists of ints mod q) and its pivot columns."""
    rows = [list(r) for r in rows]
    pivots = []
    rank = 0
    for col in range(width):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col] % q), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inv = pow(rows[rank][col], -1, q)
        rows[rank] = [v * inv % q for v in rows[rank]]
        for i in range(len(rows)):
            factor = rows[i][col]
            if i != rank and factor:
                rows[i] = [(a - factor * b) % q for a, b in zip(rows[i], rows[rank])]
        pivots.append(col)
        rank += 1
    return rows[:rank], pivots


def _nullspace(rows: list, width: int, q: int) -> list:
    reduced, pivots = _rref(rows, width, q)
    out = []
    for free in range(width):
        if free in pivots:
            continue
        v = [0] * width
        v[free] = 1
        for row, col in zip(reduced, pivots):
            v[col] = -row[free] % q
        out.append(v)
    return out


def _effects(columns: list, num_detectors: int, q: int, max_degree: int | None) -> tuple:
    """
    The errors of one subgroup with generator effects `columns` (dicts target -> value).

    Returns (elements, pure): elements is a list of (coefficients, detectors, observables), and
    pure is one element that flips only observables, or None.  At q = 2 every element of the
    subgroup is listed.  At q > 2 only those of minimal detector support are, one for each line:
    any other element is a sum of these from the same mechanism, each with no more detectors.
    """
    r = len(columns)
    dets = sorted({t for col in columns for t, v in col.items() if t < num_detectors and v % q})
    obs = sorted({t for col in columns for t, v in col.items() if t >= num_detectors and v % q})

    def effect(c):
        total = {}
        for a, col in zip(c, columns):
            if a:
                for t, v in col.items():
                    total[t] = (total.get(t, 0) + a * v) % q
        return ({t: v for t, v in total.items() if v and t < num_detectors},
                {t - num_detectors: v for t, v in total.items() if v and t >= num_detectors})

    det_rows = [[col.get(t, 0) % q for col in columns] for t in dets]
    for c in _nullspace(det_rows, r, q):
        d, o = effect(c)
        if o:
            return [], (tuple(c), d, o)
    if not obs and not dets:
        return [], None
    seen, elements = set(), []

    def keep(c):
        d, o = effect(c)
        if not d or (max_degree is not None and len(d) > max_degree):
            return
        key = tuple(sorted(d.items()))
        if key not in seen:
            seen.add(key)
            elements.append((tuple(c), d, o))

    if r == 1:
        keep([1])
    elif q == 2:
        for bits in range(1, 1 << r):
            keep([(bits >> j) & 1 for j in range(r)])
    else:
        # A basis of coefficient space modulo the combinations with no effect at all.
        _, pivots = _rref(det_rows, r, q)
        rank = len(pivots)
        basis = [[int(j == p) for j in range(r)] for p in pivots]
        image = [[sum(row[j] * b[j] for j in range(r)) % q for b in basis] for row in det_rows]
        supports = set()
        for zero in combinations(range(len(dets)), rank - 1):
            null = _nullspace([image[i] for i in zero], rank, q)
            if len(null) != 1:
                continue
            a = null[0]
            support = tuple(i for i, row in enumerate(image) if sum(x * y for x, y in zip(row, a)) % q)
            if support in supports:
                continue
            supports.add(support)
            keep([sum(a[i] * basis[i][j] for i in range(rank)) % q for j in range(r)])
    return elements, None


@_kernel
def _inverse(a, q):
    u, r, x0, x1 = q, a % q, 0, 1
    while r:
        quotient = u // r
        u, r = r, u - quotient * r
        x0, x1 = x1, x0 - quotient * x1
    return x0 % q


@_kernel
def _simple_elements(q, nd, max_degree, n_gens, first_gen, sizes, first_entry, target, value, todo, out_start,
                     out_target, out_value, out_mechanism, out_bits):
    """
    The elements of the mechanisms `todo`: the one generator of a mechanism of rank 1, and every
    sum of generators at q = 2.  Writes their flips, targets rising, into the out_ arrays, which the
    caller sized for the worst case.  Returns (elements, pure element or -1).
    """
    count, at, pure = 0, 0, -1
    for m in todo:
        r = n_gens[m]
        for bits in range(1, 1 << r):
            end = at
            for j in range(r):
                if not (bits >> j) & 1:
                    continue
                g = first_gen[m] + j
                for e in range(first_entry[g], first_entry[g] + sizes[g]):
                    # Insert into the flips so far, which are sorted by target.
                    t, v = target[e], value[e]
                    w = end
                    while w > at and out_target[w - 1] > t:
                        w -= 1
                    if w > at and out_target[w - 1] == t:
                        out_value[w - 1] = (out_value[w - 1] + v) % q
                    elif v:
                        for x in range(end, w, -1):
                            out_target[x], out_value[x] = out_target[x - 1], out_value[x - 1]
                        out_target[w], out_value[w] = t, v
                        end += 1
            w, degree = at, 0
            for x in range(at, end):
                if out_value[x]:
                    out_target[w], out_value[w] = out_target[x], out_value[x]
                    degree += out_target[x] < nd
                    w += 1
            if w == at or (max_degree >= 0 and degree > max_degree):
                continue
            if degree == 0 and pure >= 0:
                continue
            if degree == 0:
                pure = count
            out_mechanism[count], out_bits[count] = m, bits
            count += 1
            at = w
            out_start[count] = at
    return count, pure


@_kernel
def _distinct(q, nd, start, target, value, table):
    """Which elements are the first with their flips up to a multiple.  `table` is -1, a power of two long."""
    n = start.shape[0] - 1
    first = np.zeros(n, np.bool_)
    scale = np.ones(n, np.int64)
    mask = table.shape[0] - 1
    for i in range(n):
        a, b = start[i], start[i + 1]
        if a == b or target[a] >= nd:
            continue
        if q != 2:
            scale[i] = _inverse(value[a], q)
        h = 1469598103934665603
        for x in range(a, b):
            h = (h ^ target[x]) * 1099511628211
            h = (h ^ (value[x] * scale[i] % q)) * 1099511628211
        h = (h ^ (h >> 29)) & mask
        while table[h] >= 0:
            j = table[h]
            c = start[j]
            if start[j + 1] - c == b - a:
                for x in range(a, b):
                    y = c + x - a
                    if target[x] != target[y] or value[x] * scale[i] % q != value[y] * scale[j] % q:
                        break
                else:
                    break
            h = (h + 1) & mask
        if table[h] < 0:
            table[h] = i
            first[i] = True
    return first


class _Errors:
    """
    The errors of a model, element by element.  Element i flips `target[start[i]:start[i + 1]]`
    (detectors first, then num_detectors + observable) by `value[...]`, comes from mechanism
    `mechanism[i]` and is the sum of its generators with `coefficients(i)`.  `distinct` lists the
    elements with distinct flips up to a multiple.  At q > 2, `groups` holds the elements of each
    mechanism (or table row) that has more than one.  `pure` is an error that flips observables and
    no detector, if any.
    """

    def __init__(self, dem: DetectorErrorModel, max_degree: int | None):
        q = self.q = int(dem.dimension)
        nd = self.num_detectors = int(dem.num_detectors)
        self.dem = dem
        mech_prob, n_gens, sizes, ent_target, ent_value = dem._flatten()
        tabled = np.array([m.table is not None for m in dem.mechanisms], np.bool_)
        live = mech_prob != 0
        simple = live & ~tabled & ((n_gens == 1) | ((q == 2) & (n_gens <= 16)))
        first_gen = np.cumsum(n_gens) - n_gens
        first_entry = np.cumsum(sizes) - sizes
        entries_before = np.concatenate([[0], np.cumsum(sizes)])
        entries = entries_before[first_gen + n_gens] - entries_before[first_gen]
        todo = np.flatnonzero(simple)
        many = (1 << n_gens[todo]) - 1
        # Each sum of generators uses each entry of them at most once.
        room = int((many * entries[todo]).sum())
        start = np.zeros(int(many.sum()) + 1, np.int64)
        target, value = np.empty(room, np.int64), np.empty(room, np.int64)
        mechanism, bits = np.empty(len(start) - 1, np.int64), np.empty(len(start) - 1, np.int64)
        count, pure = _simple_elements(q, nd, -1 if max_degree is None else max_degree, n_gens, first_gen, sizes,
                                       first_entry, ent_target, ent_value, todo, start, target, value,
                                       mechanism, bits)
        self.pure = None
        if pure >= 0:
            m = int(mechanism[pure])
            flips = {int(t) - nd: int(v) for t, v in zip(target[start[pure]:start[pure + 1]],
                                                         value[start[pure]:start[pure + 1]])}
            c = tuple((int(bits[pure]) >> j) & 1 for j in range(int(n_gens[m])))
            self.pure = (m, c, {}, flips)

        # The others, one at a time.
        more_start, more_target, more_value, more_mechanism, more_coefficients = [], [], [], [], []
        self.groups = []
        for index in np.flatnonzero(live & ~simple).tolist():
            mech = dem.mechanisms[index]
            generators = mech.generators
            if mech.table is None:
                subgroups = [(None, generators)]
            else:
                subgroups = []
                for row, p in zip(mech.table.coefficients.tolist(), mech.table.probabilities.tolist()):
                    if p:
                        column = {}
                        for a, gen in zip(row, generators):
                            for t, v in gen.items():
                                column[t] = (column.get(t, 0) + a * v) % q
                        subgroups.append((row, [column]))
            for row, columns in subgroups:
                elements, pure = _effects(columns, nd, q, max_degree)
                if pure is not None and self.pure is None:
                    self.pure = (index, self._lift(pure[0], row), pure[1], pure[2])
                if len(elements) > 1 and q > 2:
                    self.groups.append(list(range(count + len(more_mechanism), count + len(more_mechanism)
                                                  + len(elements))))
                for c, d, o in elements:
                    flips = sorted(d.items()) + sorted((nd + k, v) for k, v in o.items())
                    more_target += [t for t, _ in flips]
                    more_value += [v for _, v in flips]
                    more_start.append(len(flips))
                    more_mechanism.append(index)
                    more_coefficients.append(self._lift(c, row))
        used = int(start[count])
        self.start = np.concatenate([start[:count + 1], used + np.cumsum(np.array(more_start, np.int64))])
        self.target = np.concatenate([target[:used], np.array(more_target, np.int64)])
        self.value = np.concatenate([value[:used], np.array(more_value, np.int64)])
        self.mechanism = np.concatenate([mechanism[:count], np.array(more_mechanism, np.int64)])
        self._bits, self._n_gens, self._more = bits[:count], n_gens, more_coefficients
        table = np.full(1 << max(4, (2 * len(self.mechanism)).bit_length()), -1, np.int64)
        self.distinct = np.flatnonzero(_distinct(q, nd, self.start, self.target, self.value, table))

    def _lift(self, c, row):
        """Coefficients over the generators of the mechanism."""
        if row is None:
            return tuple(c)
        return tuple(a * c[0] % self.q for a in row)

    def coefficients(self, i: int) -> tuple:
        if i >= len(self._bits):
            return self._more[i - len(self._bits)]
        bits, rank = int(self._bits[i]), int(self._n_gens[self.mechanism[i]])
        return tuple((bits >> j) & 1 for j in range(rank))

    def flips(self, i: int) -> tuple:
        """The detector and observable values that element i adds, as two dicts."""
        nd = self.num_detectors
        a, b = int(self.start[i]), int(self.start[i + 1])
        pairs = list(zip(self.target[a:b].tolist(), self.value[a:b].tolist()))
        return {t: v for t, v in pairs if t < nd}, {t - nd: v for t, v in pairs if t >= nd}

    def combine(self, parts: list) -> ModelError | None:
        """The error sum_i a_i element_i of one mechanism, parts = [(i, a_i)], or None if it is zero."""
        q = self.q
        coefficients, detectors, observables = None, {}, {}
        for i, a in parts:
            c = [a * x % q for x in self.coefficients(i)]
            coefficients = c if coefficients is None else [(x + y) % q for x, y in zip(coefficients, c)]
            for total, effect in zip((detectors, observables), self.flips(i)):
                for t, v in effect.items():
                    total[t] = (total.get(t, 0) + a * v) % q
        if not any(coefficients):
            return None
        mech = int(self.mechanism[parts[0][0]])
        m = self.dem.mechanisms[mech]
        return ModelError(mech, tuple(coefficients), {t: v for t, v in detectors.items() if v},
                          {t: v for t, v in observables.items() if v}, float(m.probability), m.source)

    def make_pure(self) -> ErrorSet:
        index, c, d, o = self.pure
        m = self.dem.mechanisms[index]
        return ErrorSet([ModelError(index, c, d, o, float(m.probability), m.source)])


def _as_model(model) -> DetectorErrorModel:
    if isinstance(model, DetectorErrorModel):
        return model
    return DetectorErrorModel.from_circuit(model)


# ----------------------------------------------------------------- the graph search


@_kernel
def _potentials(n_vertices, start, other, ratio, q, potential, component_bad):
    """
    Scales each detector so that every two-detector error adds +f to one end and -f to the other.

    `start`, `other` and `ratio` are the adjacency lists of those errors, ratio[e] being the factor
    potential[other] / potential[this] that edge e asks for.  Marks the components where the
    factors contradict each other.
    """
    stack = np.zeros(n_vertices, np.int64)
    component = np.full(n_vertices, -1, np.int64)
    for root in range(n_vertices):
        if component[root] >= 0:
            continue
        component[root] = root
        potential[root] = 1
        stack[0] = root
        top = 1
        while top:
            top -= 1
            u = stack[top]
            for e in range(start[u], start[u + 1]):
                v = other[e]
                want = potential[u] * ratio[e] % q
                if component[v] < 0:
                    component[v] = root
                    potential[v] = want
                    stack[top] = v
                    top += 1
                elif potential[v] != want:
                    component_bad[root] = True
    return component


@_kernel
def _shortest_cycle(n_vertices, start, other, edge_of, sign, label, roots, q, limit):
    """
    The shortest cycle whose labels do not sum to zero mod q.

    Breadth-first trees from each root give the potential of every vertex.  An edge whose label
    disagrees with the potentials closes a cycle with a nonzero sum, and the shortest such cycle
    through a root is found this way.  Returns (length, root, edge slot) with length = limit + 1
    when there is none of length at most limit.
    """
    k = label.shape[1]
    best, best_root, best_slot = limit + 1, -1, -1
    depth = np.full(n_vertices, -1, np.int64)
    via = np.zeros(n_vertices, np.int64)
    queue = np.zeros(n_vertices, np.int64)
    potential = np.zeros((n_vertices, k), np.int64)
    used = 0
    for root in roots:
        for i in range(used):
            depth[queue[i]] = -1
        depth[root] = 0
        via[root] = -1
        potential[root] = 0
        queue[0] = root
        head, used = 0, 1
        while head < used:
            u = queue[head]
            head += 1
            if 2 * depth[u] + 1 >= best:
                break
            for s in range(start[u], start[u + 1]):
                e = edge_of[s]
                if e == via[u]:
                    continue
                v = other[s]
                if depth[v] < 0:
                    depth[v] = depth[u] + 1
                    via[v] = e
                    for j in range(k):
                        potential[v, j] = (potential[u, j] + sign[s] * label[e, j]) % q
                    queue[used] = v
                    used += 1
                else:
                    length = depth[u] + depth[v] + 1
                    if length < best:
                        for j in range(k):
                            if (potential[u, j] + sign[s] * label[e, j] - potential[v, j]) % q:
                                best, best_root, best_slot = length, root, s
                                break
    return best, best_root, best_slot


@_kernel
def _path_to_root(root, vertex, start, other, edge_of):
    """The tree of `_shortest_cycle` again (same visit order), as the edge slots from root to vertex."""
    n = start.shape[0] - 1
    via = np.full(n, -1, np.int64)
    parent = np.full(n, -1, np.int64)
    queue = np.zeros(n, np.int64)
    parent[root] = root
    queue[0] = root
    head, used = 0, 1
    while head < used and parent[vertex] < 0:
        u = queue[head]
        head += 1
        for s in range(start[u], start[u + 1]):
            v = other[s]
            if parent[v] < 0 and (via[u] < 0 or edge_of[s] != edge_of[via[u]]):
                parent[v] = u
                via[v] = s
                queue[used] = v
                used += 1
    path = np.zeros(n, np.int64)
    length = 0
    while vertex != root:
        path[length] = via[vertex]
        length += 1
        vertex = parent[vertex]
    return path[:length]


@_kernel
def _cover(ends, order, covered):
    """Adds to `covered` until it has an end of every edge of `order`; returns the vertices added."""
    roots = np.zeros(covered.shape[0], np.int64)
    count = 0
    for e in order:
        a, b = ends[e, 0], ends[e, 1]
        if not (covered[a] or covered[b]):
            covered[a] = True
            roots[count] = a
            count += 1
    return roots[:count]


def _graph_edges(errors: _Errors) -> tuple:
    """
    The edges of the graph as two arrays of element numbers, the second -1 for most.

    One element flips one or two detectors.  Two elements are a mechanism that can flip each of two
    detectors on its own: it is one error that flips both with any ratio (q > 2 only, since at
    q = 2 the sum of the two is an element itself).
    """
    nd = errors.num_detectors
    before = np.concatenate([[0], np.cumsum(errors.target < nd)])
    degree = before[errors.start[1:]] - before[errors.start[:-1]]
    first = errors.distinct[degree[errors.distinct] <= 2]
    second = np.full(len(first), -1, np.int64)
    pairs = [], []
    seen = set()
    for group in errors.groups:
        single = [i for i in group if degree[i] == 1]
        for i, j in combinations(single, 2):
            a, b = errors.flips(i), errors.flips(j)
            key = tuple((tuple(d), tuple(sorted((k, v * pow(next(iter(d.values())), -1, errors.q) % errors.q)
                                                for k, v in o.items()))) for d, o in (a, b))
            if key[0][0] != key[1][0] and key not in seen:
                seen.add(key)
                pairs[0].append(i)
                pairs[1].append(j)
    return (np.concatenate([first, np.array(pairs[0], np.int64)]),
            np.concatenate([second, np.array(pairs[1], np.int64)]))


def _graph_search(errors: _Errors, edges: tuple, max_size: int):
    """
    Shortest logical set among the edges of `_graph_edges`.

    Returns (ErrorSet or None, exact): exact is False when some part of the graph has gains that no
    scaling of the detectors removes (possible at q > 2 only), and was left out here.
    """
    q, nd = errors.q, errors.num_detectors
    first, second = edges
    m = len(first)
    if m == 0:
        return None, True
    boundary = nd
    start_of, target, value = errors.start, errors.target, errors.value
    ends = np.full((m, 2), boundary, np.int64)
    h = np.ones((m, 2), np.int64)
    free = second >= 0
    # The first one or two entries of an element are its detectors.
    at = start_of[first]
    ends[:, 0], h[:, 0] = target[at], value[at]
    two = ~free & (start_of[first + 1] - at > 1)
    two[two] = target[at[two] + 1] < nd
    ends[two, 1], h[two, 1] = target[at[two] + 1], value[at[two] + 1]
    other_at = start_of[second[free]]
    ends[free, 1], h[free, 1] = target[other_at], value[other_at]
    exact = True
    potential = np.ones(nd + 1, np.int64)
    unbalanced = np.zeros(nd + 1, np.bool_)
    if q > 2 and two.any():
        # One error with coefficient c adds f = potential[a] * c * h_a to a and -f to b.
        a, b = ends[two, 0], ends[two, 1]
        forward = np.array([(-x * pow(y, -1, q)) % q for x, y in h[two].tolist()], np.int64)
        backward = np.array([pow(f, -1, q) for f in forward.tolist()], np.int64)
        source = np.concatenate([a, b])
        order = np.argsort(source, kind="stable")
        start = np.searchsorted(source[order], np.arange(nd + 2))
        other = np.concatenate([b, a])[order]
        ratio = np.concatenate([forward, backward])[order]
        bad = np.zeros(nd + 1, np.bool_)
        component = _potentials(nd + 1, start, other, ratio, q, potential, bad)
        unbalanced = bad[component]
        exact = not unbalanced.any()

    # The observable entries of an element follow its detector entries.
    observable = np.flatnonzero(target >= nd)
    used = np.unique(target[observable])
    if not len(used):
        return None, exact
    element = np.searchsorted(start_of, observable, side="right") - 1
    k = len(used)
    obs = np.zeros((len(start_of) - 1, k), np.int64)
    obs[element, np.searchsorted(used, target[observable])] = value[observable]
    # flow[e, side] is the flow per unit coefficient of each element, and the label of an edge is
    # what one unit of flow from its first end to the second adds to the observables.
    flow = np.ones((m, 2), np.int64)
    flow[:, 0] = potential[ends[:, 0]] * h[:, 0] % q
    flow[free, 1] = -potential[ends[free, 1]] * h[free, 1] % q
    label = obs[first].copy()
    if q > 2:
        for e in np.flatnonzero(label.any(axis=1) | free).tolist():
            total = label[e] * pow(int(flow[e, 0]), -1, q) % q
            if free[e]:
                total = (total + obs[second[e]] * pow(int(flow[e, 1]), -1, q)) % q
            label[e] = total
    ids = np.flatnonzero(~unbalanced[ends[:, 0]] & ~unbalanced[ends[:, 1]])
    source = np.concatenate([ends[ids, 0], ends[ids, 1]])
    order = np.argsort(source, kind="stable")
    start = np.searchsorted(source[order], np.arange(nd + 2))
    other = np.concatenate([ends[ids, 1], ends[ids, 0]])[order]
    edge_of = np.concatenate([ids, ids])[order]
    sign = np.concatenate([np.ones(len(ids), np.int64), np.full(len(ids), -1, np.int64)])[order]
    # Every cycle with a nonzero sum has a labelled edge, so roots that touch all of them will do.
    covered = np.zeros(nd + 1, np.bool_)
    covered[boundary] = True
    roots = np.concatenate([[boundary], _cover(ends, ids[label[ids].any(axis=1)], covered)])
    length, root, slot = _shortest_cycle(nd + 1, start, other, edge_of, sign, label, roots, q,
                                         min(max_size, 2 ** 62))
    if length > max_size:
        return None, exact
    u = int(np.searchsorted(start, slot, side="right") - 1)
    v = int(other[slot])
    out_path = _path_to_root(root, u, start, other, edge_of)
    back_path = _path_to_root(root, v, start, other, edge_of)
    total: dict = {}
    # One unit of flow round the cycle: root -> u, the closing edge, v -> root.
    for slots, direction in ((out_path.tolist(), 1), ([slot], 1), (back_path.tolist(), -1)):
        for s in slots:
            e = int(edge_of[s])
            total[e] = (total.get(e, 0) + direction * int(sign[s])) % q
    result = ErrorSet()
    for e, f in total.items():
        if f:
            elements = [int(first[e])] + ([int(second[e])] if free[e] else [])
            result.append(errors.combine([(i, f * pow(int(flow[e, side]), -1, q) % q)
                                          for side, i in enumerate(elements)]))
    result.sort(key=lambda error: error.mechanism)
    return result, exact


# ----------------------------------------------------------------- the exact search


def _solution(errors: _Errors, units: list, chosen: list):
    """The errors of the chosen units with coefficients that make them logical, or None."""
    q = errors.q
    columns = [i for u in chosen for i in units[u]]
    flips = [errors.flips(i) for i in columns]
    dets = sorted({t for d, _ in flips for t in d})
    rows = [[d.get(t, 0) for d, _ in flips] for t in dets]
    for v in _nullspace(rows, len(columns), q):
        total: dict = {}
        for a, (_, observables) in zip(v, flips):
            for k, o in observables.items():
                total[k] = (total.get(k, 0) + a * o) % q
        if any(total.values()):
            scales = iter(v)
            found = [errors.combine([(i, next(scales)) for i in units[u]]) for u in chosen]
            return ErrorSet(sorted((e for e in found if e is not None), key=lambda e: e.mechanism))
    return None


def _exact_search(errors: _Errors, units: list, max_size: int):
    """
    A smallest logical set of at most `max_size` errors, or None.  A unit is the elements that one
    error can combine.  Exact: a smallest logical set is connected through its detectors, and so
    can be grown one error at a time.
    """
    supports = [frozenset(t for i in unit for t in errors.flips(i)[0]) for unit in units]
    touching: dict = {}
    for u, support in enumerate(supports):
        for t in support:
            touching.setdefault(t, []).append(u)
    degree = max(map(len, supports), default=0)
    logical = [u for u, unit in enumerate(units) if any(errors.flips(i)[1] for i in unit)]

    def grow(chosen: frozenset, dets: frozenset, odd: frozenset, size: int, visited: set):
        found = _solution(errors, units, sorted(chosen))
        if found is not None:
            return found
        left = size - len(chosen)
        # A detector flipped by one chosen element alone must be flipped again.
        if left == 0 or len(odd) > left * degree:
            return None
        for t in (sorted(odd)[:1] if odd else sorted(dets)):
            for u in touching.get(t, ()):
                if u in chosen:
                    continue
                grown = chosen | {u}
                if grown in visited:
                    continue
                visited.add(grown)
                mine = supports[u]
                once = (odd - mine) | (mine - dets) if len(units[u]) == 1 else odd - mine
                out = grow(grown, dets | mine, once, size, visited)
                if out is not None:
                    return out
        return None

    for size in range(1, max_size + 1):
        visited: set = set()
        for first in logical:
            single = supports[first] if len(units[first]) == 1 else frozenset()
            out = grow(frozenset([first]), supports[first], single, size, visited)
            if out is not None:
                return out
    return None


def _independent(errors: _Errors, group: list) -> list:
    """Elements of `group` that span all of its effects."""
    flips = [errors.flips(i)[0] for i in group]
    targets = sorted({t for d in flips for t in d})
    rows = [[d.get(t, 0) for d in flips] for t in targets]
    return [group[p] for p in _rref(rows, len(group), errors.q)[1]]


# ----------------------------------------------------------------- the truncated search

# A partial set is stored as the words n, (detector, value) n times by rising detector, then one
# value per observable, at `offset[i]` of a pool.


@_kernel
def _grow(array, need):
    out = np.empty(max(need, 2 * array.shape[0]), np.int64)
    out[:array.shape[0]] = array
    return out


@_kernel
def _hash(pool, at, length):
    h = 1469598103934665603
    for i in range(at, at + length):
        h = (h ^ pool[i]) * 1099511628211
    return h ^ (h >> 29)


@_kernel
def _breadth_first(q, k, start, det, val, obs, at_start, at_element, max_size, max_detectors, no_degree_increase):
    """
    The states of `_truncated_search` in breadth-first order.  Returns (found, parent, element,
    coefficient): found is the index of the first state with no detector and a nonzero observable,
    or -1.
    """
    m = start.shape[0] - 1
    pool = np.empty(1 << 12, np.int64)
    offset = np.empty(1 << 10, np.int64)
    parent = np.empty(1 << 10, np.int64)
    element = np.empty(1 << 10, np.int64)
    coefficient = np.empty(1 << 10, np.int64)
    table = np.full(1 << 11, -1, np.int64)
    states, used = 0, 0
    head, level_end, depth = 0, 0, 1
    seeding = 0
    while True:
        if seeding < m:
            i, c, previous = seeding, 1, -1
            seeding += 1
            n_old, base = 0, 0
            seen_logical = False
            for j in range(k):
                seen_logical |= obs[i, j] != 0
            if not seen_logical:
                continue
            first, last = 0, 1
        else:
            if head == level_end:
                if states == level_end or depth >= max_size:
                    break
                level_end = states
                depth += 1
            previous = head
            head += 1
            base = offset[previous]
            n_old = pool[base]
            if n_old == 0:
                continue
            first, last = at_start[pool[base + 1]], at_start[pool[base + 1] + 1]
        for slot in range(first, last):
            if previous >= 0:
                i = at_element[slot]
                c = 1
                if q != 2:
                    for s in range(start[i], start[i + 1]):
                        if det[s] == pool[base + 1]:
                            # c * val = -value
                            c, r, t, u = 1, val[s], 0, q
                            x0, x1 = 0, 1
                            while r:
                                quotient = u // r
                                u, r = r, u - quotient * r
                                x0, x1 = x1, x0 - quotient * x1
                            c = (q - pool[base + 2]) * (x0 % q) % q
                            break
            # Merge the state with c times element i into the pool.
            need = used + 1 + 2 * (n_old + start[i + 1] - start[i]) + k
            if need > pool.shape[0]:
                pool = _grow(pool, need)
            n, a, s, w = 0, 0, start[i], used + 1
            while a < n_old or s < start[i + 1]:
                ta = pool[base + 1 + 2 * a] if a < n_old else 1 << 62
                tb = det[s] if s < start[i + 1] else 1 << 62
                if ta < tb:
                    pool[w], pool[w + 1] = ta, pool[base + 2 + 2 * a]
                    a += 1
                elif tb < ta:
                    pool[w], pool[w + 1] = tb, c * val[s] % q
                    s += 1
                else:
                    v = (pool[base + 2 + 2 * a] + c * val[s]) % q
                    a += 1
                    s += 1
                    if v == 0:
                        continue
                    pool[w], pool[w + 1] = ta, v
                w += 2
                n += 1
            pool[used] = n
            logical = False
            for j in range(k):
                v = c * obs[i, j]
                if previous >= 0:
                    v += pool[base + 1 + 2 * n_old + j]
                pool[w + j] = v % q
                logical |= v % q != 0
            if n > max_detectors or (n == 0 and not logical):
                continue
            if no_degree_increase and previous >= 0 and n > n_old:
                continue
            length = 1 + 2 * n + k
            mask = table.shape[0] - 1
            h = _hash(pool, used, length) & mask
            known = False
            while table[h] >= 0:
                other = offset[table[h]]
                same = True
                for j in range(length):
                    if pool[other + j] != pool[used + j]:
                        same = False
                        break
                if same:
                    known = True
                    break
                h = (h + 1) & mask
            if known:
                continue
            if states == offset.shape[0]:
                offset = _grow(offset, states + 1)
                parent = _grow(parent, states + 1)
                element = _grow(element, states + 1)
                coefficient = _grow(coefficient, states + 1)
            offset[states], parent[states], element[states], coefficient[states] = used, previous, i, c
            table[h] = states
            states += 1
            used += length
            if n == 0:
                return states - 1, parent, element, coefficient
            if 2 * states > table.shape[0]:
                table = np.full(4 * table.shape[0], -1, np.int64)
                mask = table.shape[0] - 1
                for state in range(states):
                    o = offset[state]
                    h = _hash(pool, o, 1 + 2 * pool[o] + k) & mask
                    while table[h] >= 0:
                        h = (h + 1) & mask
                    table[h] = state
    return -1, parent, element, coefficient


def _truncated_search(errors: _Errors, max_size: int, max_detectors: int, no_degree_increase: bool):
    """
    Breadth-first over the flipped detectors and observables: each step cancels the lowest flipped
    detector with one error.  Partial sets with more than `max_detectors` flipped detectors are not
    explored.  Stim's search, with the values mod q.
    """
    nd = errors.num_detectors
    elements = errors.distinct
    m = len(elements)
    lengths = errors.start[elements + 1] - errors.start[elements]
    of = np.repeat(np.arange(m), lengths)
    take = np.repeat(errors.start[elements] - np.cumsum(lengths) + lengths, lengths) + np.arange(int(lengths.sum()))
    target, value = errors.target[take], errors.value[take]
    is_detector = target < nd
    used = np.unique(target[~is_detector])
    if not len(used):
        return None
    obs = np.zeros((m, len(used)), np.int64)
    obs[of[~is_detector], np.searchsorted(used, target[~is_detector])] = value[~is_detector]
    det, val, owner = target[is_detector], value[is_detector], of[is_detector]
    start = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=m))])
    order = np.argsort(det, kind="stable")
    at_start = np.searchsorted(det[order], np.arange(nd + 1))
    found, parent, element, coefficient = _breadth_first(
        errors.q, len(used), start, det, val, obs, at_start, owner[order], min(max_size, 2 ** 62),
        max_detectors, no_degree_increase)
    if found < 0:
        return None
    out = []
    while found >= 0:
        out.append(errors.combine([(int(elements[element[found]]), int(coefficient[found]))]))
        found = int(parent[found])
    return ErrorSet(out[::-1])


# ----------------------------------------------------------------- entry points


def shortest_graphlike_error(model, max_size: int | None = None) -> ErrorSet | None:
    """
    A smallest logical set of errors that each flip at most two detectors.

    Args:
        model (DetectorErrorModel or Circuit): A circuit is turned into its model first.
        max_size (int, optional): Give up above this size.  Defaults to no limit.

    Returns:
        ErrorSet or None: None when there is no such set of at most `max_size` errors.
    """
    errors = _Errors(_as_model(model), max_degree=2)
    if max_size is None:
        max_size = errors.num_detectors + 2
    if max_size < 1:
        return None
    if errors.pure is not None:
        return errors.make_pure()
    edges = _graph_edges(errors)
    found, exact = _graph_search(errors, edges, max_size)
    if not exact:
        # Loops with a gain other than 1 can end a chain of errors.  Look for a smaller set.
        units = [(i,) if j < 0 else (i, j) for i, j in zip(*(part.tolist() for part in edges))]
        smaller = _exact_search(errors, units, len(found) - 1 if found else max_size)
        found = smaller or found
    return found


def shortest_error(model, max_size: int, *, max_detectors: int | None = None, max_degree: int | None = None,
                   no_degree_increase: bool = False) -> ErrorSet | None:
    """
    A smallest logical set of errors of any degree, up to `max_size` errors.

    Without `max_detectors` the search is exact, and its time grows exponentially with `max_size`.
    With `max_detectors` it is Stim's truncated search: it can miss a set, and a set it returns is
    always logical.

    Args:
        model (DetectorErrorModel or Circuit): A circuit is turned into its model first.
        max_size (int): The largest number of errors to look for.
        max_detectors (int, optional): Truncated search, exploring no partial set that flips more
            detectors than this.
        max_degree (int, optional): Ignore errors that flip more detectors than this.
        no_degree_increase (bool): With `max_detectors`, never add an error that increases the
            number of flipped detectors.

    Returns:
        ErrorSet or None: None when no logical set was found.
    """
    errors = _Errors(_as_model(model), max_degree)
    if max_size < 1:
        return None
    if errors.pure is not None:
        return errors.make_pure()
    if max_detectors is None:
        if no_degree_increase:
            raise ValueError("no_degree_increase needs max_detectors")
        grouped = {i for group in errors.groups for i in group}
        units = [(i,) for i in errors.distinct.tolist() if i not in grouped]
        units += [_independent(errors, group) for group in errors.groups]
        return _exact_search(errors, units, max_size)
    return _truncated_search(errors, max_size, max_detectors, no_degree_increase)
