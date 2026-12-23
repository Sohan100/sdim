"""
The Python reference of the private `_weighting` option of the "union_find" decoder: edge lengths
from the chances of the edges, and a second pass that starts the likely partners of the first
correction half grown. "lengths" and "second_pass" turn on one of the two, "both" turns on both. Every number here is a Python int.

Without the option the decoder is `CompiledUnionFind.decode_correction`, and this module gives
the same corrections when both parts are off. It takes edges on one or two detectors from generators
only, without table mechanisms.

Lengths
    A mechanism of probability pi adds a uniform combination of its generators over Z_q. u is
    floor(pi * 2**62). S(e) is the sum of u over the mechanisms that have edge e, and SJ(a, b)
    over those that have both a and b. With A = max(1, floor(S (q - 1) / q)), the weight of an
    edge is W = lg(2**62 - A) - lg(A), 0 from chance 1/2 up, and its length is 8 W over the
    median weight, rounded half up and held in [1, 1024]. Without lengths every edge has 2.

Growth
    All invalid clusters grow at speed 1, so an edge grows at the number of invalid clusters at
    its ends. Time is an integer. At each time at which some edge is full, all the full edges are
    joined in the order in which today's decoder would reach them, and then the changed clusters
    are tested.

Second pass
    The detector graph has the detectors as vertices, and every edge of the decoder on two
    detectors joins them, those with chance 0 too. An edge on one detector joins nothing: the
    boundary is not a vertex. Every edge lies in the connected part of its first detector.
    b is a partner of a when SJ(a, b) > 0, 10 (q - 1) SJ(a, b) >= 3 q S(a), and a and b lie in
    different parts. If the whole graph is connected there are no partners. The partners of
    the edges of the first correction that are not in it start at half their length, and the
    syndrome is decoded again. The idea of matching again with the probabilities of the causes of
    the used edges is A. G. Fowler's, arXiv 1310.0863, section II.
"""

from __future__ import annotations

import math

import numpy as np

from shepherd import gf_q
from shepherd.decoders.union_find import min_weight_solution

_ONE = 1 << 62          # chance 1
_LONGEST = 1024


def lg(n: int) -> int:
    """log2 of the integer n >= 1 with 32 bits after the point, rounded down step by step."""
    k = n.bit_length() - 1
    x = n << (63 - k)
    r = k
    for _ in range(32):
        x = (x * x) >> 63
        b = x >> 64
        x >>= b
        r = 2 * r + b
    return r


def edge_chances(dem, decoder) -> tuple[list[int], list[dict[int, int]]]:
    """(S, SJ): S[e] and SJ[a] = {b: SJ(a, b)} for the edges of the compiled `decoder`."""
    q = dem.dimension
    nd = dem.num_detectors
    edge_of = {tuple(zip(dets, coefs)): e
               for e, (dets, coefs) in enumerate(zip(decoder.edge_dets, decoder.edge_coefs))}
    lines = dem.to_generator_lines()
    of_mechanism: dict[int, set[int]] = {}
    for line, m in zip(lines.mechanisms, lines.line_mechanism):
        dets = sorted((t, v % q) for t, v in line.generators[0].items() if t < nd and v % q)
        if not dets:
            continue
        inverse = pow(dets[0][1], -1, q)
        of_mechanism.setdefault(m, set()).add(edge_of[tuple((t, v * inverse % q) for t, v in dets)])
    total = [0] * len(decoder.edge_dets)
    joint: list[dict[int, int]] = [{} for _ in decoder.edge_dets]
    for m, edges in of_mechanism.items():
        u = math.floor(dem.mechanisms[m].probability * float(_ONE))
        for a in edges:
            total[a] += u
            for b in edges:
                if a != b:
                    joint[a][b] = joint[a].get(b, 0) + u
    return total, joint


def edge_lengths(total: list[int], q: int, which=None) -> list[int]:
    """
    The length of every edge from its S. With `which`, `total` holds the different sums, and
    edge e has total[which[e]].
    """
    weights = []
    for s in total:
        a = max(1, s * (q - 1) // q)
        weights.append(0 if 2 * a >= _ONE else lg(_ONE - a) - lg(a))
    if which is not None:
        weights = [weights[i] for i in which.tolist()]
    order = sorted(weights)
    n = len(order)
    if n == 0:
        return []
    median2 = order[(n - 1) // 2] + order[n // 2]
    if median2 == 0:
        return [2] * n
    return [min(_LONGEST, max(1, (32 * w + median2) // (2 * median2))) for w in weights]


def parts(edge_dets) -> list[int]:
    """For every edge, the number of the connected part of the detector graph that holds it."""
    near: dict[int, list[int]] = {}
    for dets in edge_dets:
        for t in dets:
            near.setdefault(t, []).extend(u for u in dets if u != t)
    part: dict[int, int] = {}
    count = 0
    for first in near:
        if first in part:
            continue
        part[first] = number = count
        count += 1
        reached = [first]
        for t in reached:
            for u in near[t]:
                if u not in part:
                    part[u] = number
                    reached.append(u)
    return [part[dets[0]] for dets in edge_dets]


def partners(total: list[int], joint: list[dict[int, int]], q: int, part: list[int]) -> list[list[int]]:
    """The partners of every edge, in increasing order, with `part` as `parts` gives it."""
    return [sorted(b for b, s in joint[a].items()
                   if s > 0 and 10 * (q - 1) * s >= 3 * q * total[a] and part[a] != part[b])
            for a in range(len(total))]


def started(correction: list[int], partner_lists) -> list[int]:
    """The partners of the edges of a correction that are not in it."""
    used = set(correction)
    return sorted({b for a in used for b in partner_lists[a]} - used)


def correct(decoder, syndrome, lengths, partner_lists=None) -> tuple[list[int], list[int], bool]:
    """
    (edges, powers, whether every cluster became valid) for one syndrome, with these lengths and,
    when `partner_lists` is given, the second pass.
    """
    first = _grow(decoder, syndrome, lengths, {})
    start = started(first[0], partner_lists) if partner_lists is not None else []
    if not start:
        return first
    return _grow(decoder, syndrome, lengths, {b: lengths[b] // 2 for b in start})


def _grow(d, syndrome, length, start: dict[int, int]) -> tuple[list[int], list[int], bool]:
    """(edges, powers, whether every cluster became valid) of one pass."""
    q = d.dimension
    s = np.asarray(syndrome, dtype=np.int64) % q
    det_edges, edge_dets = d._det_edges, d.edge_dets
    parent: dict[int, int] = {}
    members: dict[int, list[int]] = {}      # in the order of the ranks of the roots
    full: dict[int, list[int]] = {}
    valid: dict[int, bool] = {}
    growth = dict(start)
    done: set[int] = set()

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    def new_cluster(t, is_valid):
        parent[t], members[t], full[t], valid[t] = t, [t], [], is_valid

    for t in np.nonzero(s)[0].tolist():
        new_cluster(t, False)

    while True:
        # The edges that grow, each with its speed, in the order of their keys: clusters by
        # rank, then the place of the detector, then the place of the edge at it.
        speed: dict[int, int] = {}
        for root, ok in valid.items():
            if ok:
                continue
            touched = set()
            for t in members[root]:
                for e in det_edges[t]:
                    if e not in done and e not in touched:
                        touched.add(e)
                        speed[e] = speed.get(e, 0) + 1
        if not speed:
            break
        step = min((length[e] - growth.get(e, 0) + r - 1) // r for e, r in speed.items())
        join = []
        for e, r in speed.items():
            growth[e] = growth.get(e, 0) + r * step
            if growth[e] >= length[e]:
                join.append(e)
        changed = []
        for e in join:
            done.add(e)
            root = None
            for t in edge_dets[e]:
                if t not in parent:
                    new_cluster(t, True)
                other = find(t)
                if root is None:
                    root = other
                    continue
                root = find(root)
                if root != other:
                    keep, gone = (root, other) if len(members[root]) >= len(members[other]) else (other, root)
                    parent[gone] = keep
                    members[keep] += members.pop(gone)
                    full[keep] += full.pop(gone)
                    del valid[gone]
                    root = keep
            root = find(root)
            full[root].append(e)
            changed.append(root)
        for root in {find(x) for x in changed}:
            valid[root] = gf_q.solve(d._cluster_matrix(members[root], full[root]), s[members[root]], q) is not None

    edges, powers = [], []
    for root, ok in valid.items():
        if not ok or not full[root]:
            continue
        x0, kernel = gf_q.solve_with_kernel(d._cluster_matrix(members[root], full[root]), s[members[root]], q)
        x = min_weight_solution(x0, kernel, q)
        for k in np.nonzero(x)[0].tolist():
            edges.append(full[root][k])
            powers.append(int(x[k]))
    return edges, powers, all(valid.values())


class ReferenceWeightedUnionFind:
    """One shot at a time, over the edges of a compiled "union_find" decoder of `dem`."""

    def __init__(self, dem, decoder, *, lengths: bool, second_pass: bool):
        self.decoder = decoder
        self.second_pass = second_pass
        q = dem.dimension
        total, joint = edge_chances(dem, decoder)
        self.lengths = edge_lengths(total, q) if lengths else [2] * len(total)
        self.partners = partners(total, joint, q, parts(decoder.edge_dets))

    def decode_correction(self, syndrome) -> tuple[list[int], list[int]]:
        """(edges, powers) of the correction of one syndrome."""
        found = correct(self.decoder, syndrome, self.lengths, self.partners if self.second_pass else None)
        return found[0], found[1]

    def started(self, correction: list[int]) -> list[int]:
        """The set S of the second pass for the edges of a first correction."""
        return started(correction, self.partners)

    def decode_shots(self, detections) -> np.ndarray:
        d = self.decoder
        q = d.dimension
        obs = np.asarray(d.edge_obs, dtype=np.int64).tolist()
        out = np.zeros((len(detections), d.num_observables), dtype=np.int64)
        for row, syndrome in enumerate(detections):
            edges, powers = self.decode_correction(syndrome)
            for o in range(d.num_observables):
                out[row, o] = sum(p * obs[e][o] for e, p in zip(edges, powers)) % q
        return out
