"""
Shortest undetectable logical errors of a detector error model, at every prime q.

An error here is something the circuit can do: one mechanism of the model applying one effect that
it lists with a probability above 0.  A set holds at most one effect of each mechanism, except in
the graphlike search (below).  It is
logical when its detector values sum to zero mod q and its observable values do not, and its size
is the number of errors in it, so the smallest size is the fault distance of the model.  A mechanism
without a table lists every combination of its generators.  A table mechanism lists its rows, so one
that lists X alone never applies X^2.

`shortest_graphlike_error` only uses effects that flip at most two detectors and, as Stim does,
counts each as an error of its own: a set may hold two parts of one mechanism.  `shortest_error`
uses all effects, or with `max_degree` those that flip at most that many.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from ._lazy_jit import _kernel
from ._primes import isprime
from .dem import DetectorErrorModel
from ._signals import whole_tuple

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
    """
    A list of `ModelError`, printed one error per line.

    Attributes:
        upper_bound (bool): A smaller set may exist: it came from a truncated search.
        note (str): A last line to print, or "".
    """

    upper_bound = False
    note = ""

    def __str__(self) -> str:
        return "\n".join([*map(str, self), *([self.note] if self.note else [])])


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


# The largest subgroup whose sums the truncated search lists one by one (rank 4 up to q = 7).
_MOST_LINES = 7 ** 4


def _effects(columns: list, num_detectors: int, q: int, max_degree: int | None, every: bool = False) -> tuple:
    """
    The errors of one subgroup with generator effects `columns` (dicts target -> value).

    Returns (elements, pure): elements is a list of (coefficients, detectors, observables), and
    pure is one element that flips only observables, or None.  At q = 2 every element of the
    subgroup is listed.  At q > 2 only those of minimal detector support are, one for each line:
    any other element is a sum of these from the same mechanism, each with no more detectors.  With
    `every`, one element of every line is listed, while the subgroup has at most `_MOST_LINES` of them.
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
        if every and q ** rank <= _MOST_LINES:
            for lead in range(rank):
                for rest in product(range(q), repeat=rank - lead - 1):
                    a = [0] * lead + [1, *rest]
                    keep([sum(a[i] * basis[i][j] for i in range(rank)) % q for j in range(r)])
            return elements, None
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
def _distinct(q, nd, start, target, value, skip, table):
    """Which elements are the first with their flips up to a multiple.  `table` is -1, a power of two long."""
    n = start.shape[0] - 1
    first = np.zeros(n, np.bool_)
    scale = np.ones(n, np.int64)
    mask = table.shape[0] - 1
    for i in range(n):
        a, b = start[i], start[i + 1]
        if skip[i] or a == b or target[a] >= nd:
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
    `mechanism[i]` and is the sum of its generators with `coefficients(i)`.

    A free element may be applied with any nonzero multiple.  A fixed one (a table row whose
    multiples are not all listed, q > 2 only) only as it is.  `distinct` lists the free elements
    with distinct flips up to a multiple, and every fixed one.  `members` holds the elements of each
    mechanism that has more than one.  `pure` is an error that flips observables and no detector,
    if any.
    """

    def __init__(self, dem: DetectorErrorModel, max_degree: int | None, every: bool = False):
        q = self.q = int(dem.dimension)
        if not isprime(q):
            raise ValueError(f"the error searches need a prime dimension, not {q}")
        nd = self.num_detectors = int(dem.num_detectors)
        self.dem = dem
        self.max_degree = max_degree
        mech_prob, n_gens, sizes, ent_target, ent_value = dem._flatten()
        tabled = self.tabled = np.array([m.table is not None for m in dem.mechanisms], np.bool_)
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
        count, pure = whole_tuple(_simple_elements(q, nd, -1 if max_degree is None else max_degree, n_gens, first_gen,
                                                   sizes,
                                                   first_entry, ent_target, ent_value, todo, start, target, value,
                                                   mechanism, bits))
        self.pure = None
        if pure >= 0:
            m = int(mechanism[pure])
            flips = {int(t) - nd: int(v) for t, v in zip(target[start[pure]:start[pure + 1]],
                                                         value[start[pure]:start[pure + 1]])}
            c = tuple((int(bits[pure]) >> j) & 1 for j in range(int(n_gens[m])))
            self.pure = (m, c, {}, flips)

        # The others, one at a time.
        more_start, more_target, more_value, more_mechanism, more_coefficients = [], [], [], [], []
        more_fixed, self.rows = [], {}

        def add(index, flips, coefficients, fixed):
            more_target.extend(t for t, _ in flips)
            more_value.extend(v for _, v in flips)
            more_start.append(len(flips))
            more_mechanism.append(index)
            more_coefficients.append(coefficients)
            more_fixed.append(fixed)

        for index in np.flatnonzero(live & ~simple).tolist():
            mech = dem.mechanisms[index]
            if mech.table is None:
                elements, pure = _effects(mech.generators, nd, q, max_degree, every)
                if pure is not None and self.pure is None:
                    self.pure = (index, tuple(pure[0]), pure[1], pure[2])
                for c, d, o in elements:
                    add(index, sorted(d.items()) + sorted((nd + k, v) for k, v in o.items()), tuple(c), False)
                continue
            listed: dict = {}       # flips -> the first row that has them
            for row, p in zip(mech.table.coefficients.tolist(), mech.table.probabilities.tolist()):
                if p:
                    total: dict = {}
                    for a, gen in zip(row, mech.generators):
                        for t, v in gen.items():
                            total[t] = (total.get(t, 0) + a * v) % q
                    flips = tuple(sorted((t, v) for t, v in total.items() if v))
                    if flips:
                        listed.setdefault(flips, tuple(row))
            done = set()
            for flips, row in listed.items():
                if flips in done:
                    continue
                degree = sum(t < nd for t, _ in flips)
                if max_degree is not None and degree > max_degree:
                    continue
                line = None
                if 2 < q <= len(listed) + 1:
                    line = [tuple((t, a * v % q) for t, v in flips) for a in range(1, q)]
                    if not all(multiple in listed for multiple in line):
                        line = None
                if line is not None:
                    done.update(line)
                    self.rows[count + len(more_mechanism)] = {a: listed[multiple]
                                                              for a, multiple in enumerate(line, 1)}
                if not degree and self.pure is None:
                    self.pure = (index, row, {}, {t - nd: v for t, v in flips})
                add(index, flips, row, q > 2 and line is None)
        used = int(start[count])
        self.start = np.concatenate([start[:count + 1], used + np.cumsum(np.array(more_start, np.int64))])
        self.target = np.concatenate([target[:used], np.array(more_target, np.int64)])
        self.value = np.concatenate([value[:used], np.array(more_value, np.int64)])
        self.mechanism = np.concatenate([mechanism[:count], np.array(more_mechanism, np.int64)])
        self.fixed = np.concatenate([np.zeros(count, np.bool_), np.array(more_fixed, np.bool_)])
        self._bits, self._n_gens, self._more = bits[:count], n_gens, more_coefficients
        table = np.full(1 << max(4, (2 * len(self.mechanism)).bit_length()), -1, np.int64)
        first = _distinct(q, nd, self.start, self.target, self.value, self.fixed, table)
        first[self.fixed] = self._detects()[self.fixed]
        self.distinct = np.flatnonzero(first)
        shared = np.bincount(self.mechanism, minlength=len(n_gens))[self.mechanism] > 1
        self.members: dict = {}
        for i in np.flatnonzero(shared).tolist():
            self.members.setdefault(int(self.mechanism[i]), []).append(i)

    def _detects(self) -> np.ndarray:
        """Which elements flip a detector (their first target is one)."""
        out = np.zeros(len(self.mechanism), np.bool_)
        nonempty = self.start[1:] > self.start[:-1]
        out[nonempty] = self.target[self.start[:-1][nonempty]] < self.num_detectors
        return out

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
        mech = int(self.mechanism[parts[0][0]])
        coefficients, detectors, observables = None, {}, {}
        for i, a in parts:
            if not a % q:
                continue
            if self.tabled[mech]:
                # One element only.  A free one stands for a line of rows.
                c = list(self.rows[i][a % q]) if i in self.rows else list(self.coefficients(i))
                if i not in self.rows and a % q != 1:
                    c = [a * x % q for x in c]      # q = 2
            else:
                c = [a * x % q for x in self.coefficients(i)]
            coefficients = c if coefficients is None else [(x + y) % q for x, y in zip(coefficients, c)]
            for total, effect in zip((detectors, observables), self.flips(i)):
                for t, v in effect.items():
                    total[t] = (total.get(t, 0) + a * v) % q
        if coefficients is None or not any(coefficients):
            return None
        m = self.dem.mechanisms[mech]
        return ModelError(mech, tuple(coefficients), {t: v for t, v in detectors.items() if v},
                          {t: v for t, v in observables.items() if v}, float(m.probability), m.source)

    def merged(self, found: list) -> ErrorSet | None:
        """
        `found` with at most one error to a mechanism: errors of one mechanism are added up.  None
        when such a sum is not an error: a table mechanism, or more detectors than `max_degree`.
        """
        q = self.q
        by_mechanism: dict = {}
        for error in found:
            by_mechanism.setdefault(error.mechanism, []).append(error)
        out = ErrorSet()
        for mech, errors in by_mechanism.items():
            if len(errors) == 1:
                out.append(errors[0])
                continue
            if self.tabled[mech]:
                return None
            totals = [{}, {}]
            for error in errors:
                for total, effect in zip(totals, (error.detectors, error.observables)):
                    for t, v in effect.items():
                        total[t] = (total.get(t, 0) + v) % q
            detectors, observables = ({t: v for t, v in total.items() if v} for total in totals)
            if self.max_degree is not None and len(detectors) > self.max_degree:
                return None
            coefficients = tuple(sum(column) % q for column in zip(*(e.coefficients for e in errors)))
            if any(coefficients):
                first = errors[0]
                out.append(ModelError(mech, coefficients, detectors, observables, first.probability, first.source))
        out.sort(key=lambda error: error.mechanism)
        return out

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
    first = errors.distinct[(degree[errors.distinct] <= 2) & ~errors.fixed[errors.distinct]]
    second = np.full(len(first), -1, np.int64)
    pairs = [], []
    seen = set()
    for mech, group in errors.members.items():
        if errors.tabled[mech] or errors.q == 2:
            continue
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
    length, root, slot = whole_tuple(_shortest_cycle(nd + 1, start, other, edge_of, sign, label, roots, q,
                                                     min(max_size, 2 ** 62)))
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
    free = [i for u in chosen if not errors.fixed[units[u][0]] for i in units[u]]
    fixed = [units[u][0] for u in chosen if errors.fixed[units[u][0]]]
    flips = [errors.flips(i) for i in free]
    given: tuple = ({}, {})
    for i in fixed:
        for total, effect in zip(given, errors.flips(i)):
            for t, v in effect.items():
                total[t] = (total.get(t, 0) + v) % q
    dets = sorted({t for d, _ in flips for t in d} | {t for t, v in given[0].items() if v})
    # The free coefficients x with sum x_i d_i = -given, as one solution and the nullspace.
    rows = [[d.get(t, 0) for d, _ in flips] + [given[0].get(t, 0)] for t in dets]
    reduced, pivots = _rref(rows, len(free) + 1, q)
    if len(free) in pivots:
        return None
    particular = [0] * len(free)
    for row, col in zip(reduced, pivots):
        particular[col] = -row[-1] % q
    null = _nullspace([row[:-1] for row in reduced], len(free), q)

    def observed(x, base):
        total = dict(base)
        for a, (_, observables) in zip(x, flips):
            for k, o in observables.items():
                total[k] = (total.get(k, 0) + a * o) % q
        return any(total.values())

    x = particular if observed(particular, given[1]) else next(
        ([(a + b) % q for a, b in zip(particular, v)] for v in null if observed(v, {})), None)
    if x is None:
        return None
    scales = iter(x)
    found = [errors.combine([(i, 1 if errors.fixed[i] else next(scales)) for i in units[u]]) for u in chosen]
    return ErrorSet(sorted((e for e in found if e is not None), key=lambda e: e.mechanism))


def _exact_search(errors: _Errors, units: list, max_size: int, once: bool = True):
    """
    A smallest logical set of at most `max_size` errors, or None.  A unit is the elements that one
    error can combine, and with `once` a set holds one unit of a mechanism at most.  Exact: a smallest logical
    set is connected through its detectors, and so can be grown one error at a time.
    """
    supports = [frozenset(t for i in unit for t in errors.flips(i)[0]) for unit in units]
    owner = [int(errors.mechanism[unit[0]]) if once else u for u, unit in enumerate(units)]
    touching: dict = {}
    for u, support in enumerate(supports):
        for t in support:
            touching.setdefault(t, []).append(u)
    degree = max(map(len, supports), default=0)
    logical = [u for u, unit in enumerate(units) if any(errors.flips(i)[1] for i in unit)]

    def grow(chosen: frozenset, used: frozenset, dets: frozenset, odd: frozenset, size: int, visited: set):
        found = _solution(errors, units, sorted(chosen))
        if found is not None:
            return found
        left = size - len(chosen)
        # A detector flipped by one chosen element alone must be flipped again.
        if left == 0 or len(odd) > left * degree:
            return None
        for t in (sorted(odd)[:1] if odd else sorted(dets)):
            for u in touching.get(t, ()):
                if owner[u] in used:
                    continue
                grown = chosen | {u}
                if grown in visited:
                    continue
                visited.add(grown)
                mine = supports[u]
                once = (odd - mine) | (mine - dets) if len(units[u]) == 1 else odd - mine
                out = grow(grown, used | {owner[u]}, dets | mine, once, size, visited)
                if out is not None:
                    return out
        return None

    for size in range(1, max_size + 1):
        visited: set = set()
        for first in logical:
            single = supports[first] if len(units[first]) == 1 else frozenset()
            out = grow(frozenset([first]), frozenset([owner[first]]), supports[first], single, size, visited)
            if out is not None:
                return out
    return None


def _independent(errors: _Errors, group: list) -> list:
    """Elements of `group` that span all of its effects."""
    flips = [errors.flips(i)[0] for i in group]
    targets = sorted({t for d in flips for t in d})
    rows = [[d.get(t, 0) for d in flips] for t in targets]
    return [group[p] for p in _rref(rows, len(group), errors.q)[1]]


def _units(errors: _Errors) -> list:
    """
    The units of the exact search.  Elements of a mechanism without a table combine freely: all of
    them without a degree limit, and with one every largest set whose detectors together stay within
    it.  A table row is a unit by itself.
    """
    q, limit = errors.q, errors.max_degree
    units = []
    for mech, group in errors.members.items():
        if errors.tabled[mech] or q == 2:
            units += [(i,) for i in group]
        elif limit is None:
            units.append(tuple(_independent(errors, group)))
        else:
            supports = [frozenset(errors.flips(i)[0]) for i in group]
            unions = set(supports)
            todo = list(unions)
            while todo:
                have = todo.pop()
                for other in supports:
                    both = have | other
                    if len(both) <= limit and both not in unions:
                        unions.add(both)
                        todo.append(both)
            largest = [u for u in unions if not any(u < v for v in unions)]
            for union in sorted(largest, key=sorted):
                inside = [i for i, support in zip(group, supports) if support <= union]
                units.append(tuple(_independent(errors, inside)))
    # A mechanism with one unit of one element is as good as any other with the same effect, up to
    # q - 1 of them when the element is fixed.
    count: dict = {}
    for unit in units:
        mech = int(errors.mechanism[unit[0]])
        count[mech] = count.get(mech, 0) + 1
    alone = np.ones(len(errors.mechanism), np.bool_)
    for group in errors.members.values():
        alone[group] = False
    detects = errors._detects()
    seen: dict = {}
    for i in np.flatnonzero(alone & detects).tolist():
        a, b = int(errors.start[i]), int(errors.start[i + 1])
        value = errors.value[a:b]
        if not errors.fixed[i] and q > 2:
            value = value * pow(int(value[0]), -1, q) % q
        key = (bool(errors.fixed[i]), errors.target[a:b].tobytes(), value.tobytes())
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= (q - 1 if errors.fixed[i] else 1):
            units.append((i,))
    return units


def _exists(errors: _Errors, elements) -> bool:
    """
    Whether the elements span a combination that flips an observable and no detector: needed for a
    logical set, and by linear algebra rather than by search.
    """
    q, nd = errors.q, errors.num_detectors
    basis: dict = {}        # leading detector -> vector with 1 there
    for i in elements:
        a, b = int(errors.start[i]), int(errors.start[i + 1])
        vector = dict(zip(errors.target[a:b].tolist(), errors.value[a:b].tolist()))
        while True:
            lead = min(vector, default=None)
            if lead is None:
                break
            if lead >= nd:
                return True
            other = basis.get(lead)
            if other is None:
                scale = pow(vector[lead], -1, q)
                basis[lead] = {t: v * scale % q for t, v in vector.items()}
                break
            factor = vector[lead]
            for t, v in other.items():
                new = (vector.get(t, 0) - factor * v) % q
                if new:
                    vector[t] = new
                else:
                    del vector[t]
    return False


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
def _breadth_first(q, k, start, det, val, obs, at_start, at_element, fixed, once, max_size, max_detectors,
                   no_degree_increase, max_states):
    """
    The states of `_truncated_search` in breadth-first order; found is -2 past `max_states` of them.  Returns (found, parent, element,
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
                # A fixed element is used as it is, and one that may not repeat is not repeated.
                if fixed[i] and c != 1:
                    continue
                if once[i] >= 0:
                    p = previous
                    while p >= 0 and once[element[p]] != once[i]:
                        p = parent[p]
                    if p >= 0:
                        continue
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
            if states >= max_states and n:
                return -2, parent, element, coefficient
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


def _truncated_search(errors: _Errors, max_size: int, max_detectors: int, no_degree_increase: bool,
                      max_states: int = 10_000_000):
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
    # Errors of one mechanism are added up afterwards where their sum is again an error.  Where it
    # need not be (a table, or a degree limit) the search does not take two.
    mechanism = errors.mechanism[elements]
    once = mechanism.copy()
    if errors.max_degree is None:
        once[~errors.tabled[mechanism]] = -1
    else:
        many = np.zeros(len(errors.tabled), np.bool_)
        many[list(errors.members)] = True
        once[~errors.tabled[mechanism] & ~many[mechanism]] = -1
    found, parent, element, coefficient = whole_tuple(_breadth_first(
        errors.q, len(used), start, det, val, obs, at_start, owner[order], errors.fixed[elements], once,
        min(max_size, 2 ** 62), max_detectors, no_degree_increase, max_states))
    if found == -2:
        raise ValueError(f"the truncated search stopped after {max_states} partial sets without an answer: lower "
                         "max_detectors, max_degree or max_size, or raise max_states (about 170 bytes a set)")
    if found < 0:
        return None
    out = []
    while found >= 0:
        out.append(errors.combine([(int(elements[element[found]]), int(coefficient[found]))]))
        found = int(parent[found])
    return errors.merged(out[::-1])


# ----------------------------------------------------------------- entry points


def _settled_by_the_graph(errors: _Errors, max_size: int) -> tuple:
    """
    (True, the truncated search's answer) when the graph search alone gives it, else (False, None).

    With no error flipping more than two detectors, every partial set of the truncated search is a
    path of the matching graph, so a smallest set over the graph is as small as any it can find.  It
    is the answer unless it takes one mechanism twice, which only the truncated search rules out.  At
    q > 2 it can be smaller than what the states alone give, which miss sums of one mechanism's effects.  The graph search takes time
    polynomial in the model, where the truncated one visits millions of partial sets at distance 21.
    """
    if errors.fixed[errors.distinct].any():
        return False, None
    found, exact = _graph_search(errors, _graph_edges(errors), max_size)
    if not exact:
        return False, None
    if not found:
        return True, None
    if len({error.mechanism for error in found}) != len(found):
        return False, None
    return True, errors.merged(found)


def shortest_graphlike_error(model, max_size: int | None = None) -> ErrorSet | None:
    """
    A smallest logical set of errors that each flip at most two detectors.

    The search is a shortest path search over the graph of the errors, and fast.  It turns into an
    exponential one, over sets of errors, when a smaller set could lie outside the graph: at q > 2
    with loops of errors whose ratios do not cancel, or with a table that lists a Pauli without all
    its multiples.
    Without `max_size` it first checks by linear algebra that a logical set can exist.

    Args:
        model (DetectorErrorModel or Circuit): A circuit is turned into its model first.
        max_size (int, optional): Give up above this size.  Defaults to no limit.

    Returns:
        ErrorSet or None: None when there is no such set of at most `max_size` errors.
    """
    errors = _Errors(_as_model(model), max_degree=2)
    bounded = max_size is not None
    if not bounded:
        max_size = errors.num_detectors + 2
    if max_size < 1:
        return None
    if errors.pure is not None:
        return errors.make_pure()
    edges = _graph_edges(errors)
    fixed = errors.fixed[errors.distinct].any()
    if not bounded and not _exists(errors, range(len(errors.mechanism))):
        return None
    found, exact = _graph_search(errors, edges, max_size)
    if not exact or fixed:
        # Loops with a gain other than 1 can end a chain of errors, and rows without their multiples
        # are not edges of the graph.  Look further, each part an error of its own.
        units = [(i,) if j < 0 else (i, j) for i, j in zip(*(part.tolist() for part in edges))]
        units += [(i,) for i in errors.distinct[errors.fixed[errors.distinct]].tolist()]
        smaller = _exact_search(errors, units, len(found) - 1 if found else max_size, once=False)
        found = smaller or found
    return found


def shortest_error(model, max_size: int, *, max_detectors: int | None = None, max_degree: int | None = None,
                   no_degree_increase: bool = False, max_states: int = 10_000_000) -> ErrorSet | None:
    """
    A smallest logical set of errors of any degree, up to `max_size` errors.

    Without `max_detectors` the search is exact, and its time grows exponentially with `max_size`.
    With `max_detectors` it is Stim's truncated search: it can miss a set, and a set it returns is
    always logical.  At odd q its size is an upper bound only, however large `max_detectors` is,
    since each step must cancel a detector and uses a listed effect of smallest support, and None can
    mean only that no set was found within these limits.  To be sure of the smallest size, or that
    there is none up to `max_size`, run the exact search, without `max_detectors`.  A set that may be
    larger than the smallest has `upper_bound` True, and says so when printed at odd q.

    Args:
        model (DetectorErrorModel or Circuit): A circuit is turned into its model first.
        max_size (int): The largest number of errors to look for.
        max_detectors (int, optional): Truncated search, exploring no partial set that flips more
            detectors than this.
        max_degree (int, optional): Ignore errors that flip more detectors than this: the whole
            effect of a mechanism counts, however many generators it adds up.
        no_degree_increase (bool): With `max_detectors`, never add an error that increases the
            number of flipped detectors.
        max_states (int): With `max_detectors`, the most partial sets to keep.  Past it the search
            raises ValueError, so that limits above 2 on a large model end.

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
        return _exact_search(errors, _units(errors), max_size)
    if max_degree is not None and max_degree <= 2 <= max_detectors:
        settled, found = _settled_by_the_graph(errors, max_size)
        if settled:
            return found
    if errors.q > 2:
        # The states add one listed effect at a time, so list every sum of a mechanism's effects.
        errors = _Errors(errors.dem, max_degree, every=True)
    found = _truncated_search(errors, max_size, max_detectors, no_degree_increase, max_states)
    if found is not None:
        found.upper_bound = True
        if errors.q != 2:
            found.note = "an upper bound on the size: the search without max_detectors is exact"
    return found
