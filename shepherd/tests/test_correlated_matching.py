"""Matching in two passes with correlated edges (shepherd/decoders/_correlated_matching.py)."""
import hashlib
import heapq
import copy
import itertools
import math
import os
import pickle
import random
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

from sdim import _backend
from sdim._graphlike import read_split_text, split_circuit
from shepherd.decoders import _correlated_matching as rule
from shepherd.decoders._correlated_matching import (_Corrections, _Matching, _TwoPassMatching, _correlated_graph,
                                                    _decode_shot, _probabilities, _second_weights, _tie_numbers)


def _random_text(rng, detectors, observables, errors):
    """A model in Stim's format with few different probabilities, so that many weights are equal."""
    lines = []
    for _ in range(errors):
        parts = []
        for _ in range(rng.choice([1, 1, 2, 2, 3, 4])):
            part = [f"D{x}" for x in rng.sample(range(detectors), rng.choice([1, 2, 2]))]
            parts.append(" ".join(part + [f"L{k}" for k in range(observables) if rng.random() < 0.3]))
        lines.append(f"error({rng.choice([0.01, 0.01, 0.01, 0.1, 0.4])}) " + " ^ ".join(parts))
    lines += [f"detector D{detectors - 1}", f"logical_observable L{observables - 1}"]
    return "\n".join(lines) + "\n"


def _parts(split):
    """[(flip probability, set of (lower, higher, observable mask))] per error, a double part cancelled."""
    nd = split.num_detectors
    out = []
    for p, parts in split.errors():
        keys = set()
        for part in parts:
            dets = sorted(t for t, _ in part if t < nd)
            if 1 <= len(dets) <= 2:
                keys ^= {(dets[0], dets[1] if len(dets) == 2 else nd, sum(1 << (t - nd) for t, _ in part if t >= nd))}
        out.append((p / 2, keys))
    return out


def _probability(errors, e, f=None):
    """P(e), or P(e | f), as sums over all sets of errors that matter."""
    errors = [(p, keys) for p, keys in errors if e in keys or f in keys]
    joint = given = 0.0
    for fired in itertools.product((0, 1), repeat=len(errors)):
        p = math.prod(q if x else 1 - q for x, (q, _) in zip(fired, errors))
        if f is None or sum(x for x, (_, keys) in zip(fired, errors) if f in keys) % 2:
            given += p
            joint += p * (sum(x for x, (_, keys) in zip(fired, errors) if e in keys) % 2)
    return joint / given


def _alone(errors, e):
    """P(e | none) by its definition: groups with the same other edges, taken as independent."""
    groups = {}
    for p, keys in errors:
        if e in keys:
            groups[frozenset(keys)] = groups.get(frozenset(keys), []) + [p]
    if all(len(keys) == 1 for keys in groups):
        return _probability(errors, e)

    def odd(ps):
        return (1 - math.prod(1 - 2 * p for p in ps)) / 2

    flips = []
    for keys, ps in groups.items():
        odds = odd(ps) / (1 - odd(ps))
        for f in keys - {e}:
            c = odd([p for p, k in errors if f in k and e not in k])
            odds *= c / (1 - c)
        flips.append(odds / (1 + odds))
    return odd(flips)


def _keys(graph):
    mask = [sum(1 << k for k in np.flatnonzero(row).tolist()) for row in graph.observables]
    return list(zip(graph.u.tolist(), graph.v.tolist(), mask))


def _brute_force(graph, events, weight):
    """The correction with the smallest (length, 2**e) among all sets of edges."""
    n, nd = graph.num_edges, graph.num_detectors
    sets = np.arange(1 << n)
    syndrome, total, length = (np.zeros(1 << n, dtype=np.int64) for _ in range(3))
    for e in range(n):
        inside = sets >> e & 1
        ends = 1 << int(graph.u[e]) | (1 << int(graph.v[e]) if graph.v[e] < nd else 0)
        syndrome ^= inside * ends
        total += inside * int(weight[e])
        length += inside * (int(weight[e]) * 2 ** 16 + int(graph.tie[e]))
    fits = np.flatnonzero(syndrome == sum(1 << x for x in events))
    if not len(fits):
        return None, 0
    best = fits[np.lexsort((fits, length[fits]))]
    return [e for e in range(n) if best[0] >> e & 1], int((total[fits] == total[fits].min()).sum())


def _flipped(graph, edges):
    ends = np.concatenate([graph.u[edges], graph.v[edges]])
    return np.flatnonzero(np.bincount(ends, minlength=graph.num_detectors + 1)[:-1] % 2).tolist()


def test_weights_are_those_of_the_conditional_probabilities():
    rng = random.Random(1)
    rows = 0
    for _ in range(40):
        split = read_split_text(_random_text(rng, 5, 2, 7))
        graph, errors = _correlated_graph(split), _parts(split)
        keys = _keys(graph)
        assert keys == sorted(set().union(*(k for _, k in errors)))

        def odds(p):
            p = min(max(p, 1e-300), 0.5)
            return math.log((1 - p) / p)

        first, alone = [odds(_probability(errors, e)) for e in keys], [odds(_alone(errors, e)) for e in keys]
        scale = (2 ** 24 - 1) / max(first + alone)
        assert np.abs(graph.weight - [max(1, x * scale) for x in first]).max() <= 0.51
        assert np.abs(graph.alone - [max(1, x * scale) for x in alone]).max() <= 0.51
        given = {(f, int(graph.partner[k])): (int(graph.given[k]), int(graph.unsure[k]))
                 for f in range(graph.num_edges) for k in range(graph.ptr[f], graph.ptr[f + 1])}
        rows += len(given)
        for f, e in itertools.permutations(range(graph.num_edges), 2):
            assert ((f, e) in given) == any(keys[e] in k and keys[f] in k for _, k in errors)
            if (f, e) in given:
                fired, all_ = _probability(errors, keys[e], keys[f]), _probability(errors, keys[e])
                on = _probability(errors, keys[f])
                other = (all_ - fired * on) / (1 - on)
                for got, p in zip(given[f, e], (fired, 0.7 * fired + 0.3 * other)):
                    want = max(1, odds(p) * scale)
                    assert abs(got - want) <= 0.51 + 1e-6 * want
        _check_errors(split, graph, errors, lambda p: max(1, odds(p) * scale))
    assert rows > 100


def _check_errors(split, graph, errors, weight):
    """The errors by their edges and by what they flip, each with the weight of its merged probability."""
    nd, keys = split.num_detectors, _keys(graph)
    sets, flips = {}, {}
    for (p, edges), (_, parts) in zip(errors, split.errors()):
        if edges:
            sets.setdefault(tuple(sorted(keys.index(e) for e in edges)), []).append(p)
        targets = [t for part in parts for t, _ in part]
        odd = tuple(sorted(t for t in set(targets) if targets.count(t) % 2))
        if odd and odd[0] < nd:
            flips.setdefault(odd, []).append(p)
    for want, ptr, entries, weights in ((sets, graph.set_ptr, graph.set_edge, graph.set_weight),
                                        (flips, graph.error_ptr, graph.error_target, graph.error_weight)):
        got = {tuple(entries[a:b].tolist()): w for a, b, w in zip(ptr, ptr[1:], weights.tolist())}
        assert got.keys() == want.keys()
        for key, ps in want.items():
            assert abs(got[key] - weight((1 - math.prod(1 - 2 * p for p in ps)) / 2)) <= 0.51


def _exact_weights(split, graph):
    """(alone, weight, given and unsure by pair, room for rounding) from the module docstring in exact fractions."""
    keys = _keys(graph)
    errors = [(Fraction(p), {keys.index(k) for k in found}) for p, found in _parts(split) if p > 0]

    def odd(ps):
        return (1 - math.prod((1 - 2 * p for p in ps), start=Fraction(1))) / 2

    def odds(p):
        if p >= Fraction(1, 2):
            return 0.0
        p = max(p, Fraction(1e-300))
        x = (1 - p) / p
        found = math.log1p(float(x - 1)) if x < 2 else math.log(x)
        return found if found >= 2.0 ** -30 else 0.0

    n = len(keys)
    every = [odd([p for p, k in errors if e in k]) for e in range(n)]
    alone, given, unsure = [], {}, {}
    for e in range(n):
        groups = {}
        for p, k in errors:
            if e in k:
                groups.setdefault(frozenset(k - {e}), []).append(p)
        flips = []
        for others, ps in groups.items():
            x = odd(ps) / (1 - odd(ps))
            for f in others:
                c = odd([p for p, k in errors if f in k and e not in k])
                x *= c / (1 - c)
            flips.append(x / (1 + x))
        alone.append(odd(flips) if set(groups) != {frozenset()} else every[e])
    for f, e in itertools.permutations(range(n), 2):
        a, b, c = (odd([p for p, k in errors if (e in k, f in k) == on])
                   for on in ((True, True), (True, False), (False, True)))
        if a:
            fired = (a * (1 - b) * (1 - c) + (1 - a) * b * c) / every[f]
            other = ((1 - a) * b * (1 - c) + a * (1 - b) * c) / (1 - every[f])
            given[f, e], unsure[f, e] = fired, (7 * fired + 3 * other) / 10
    top = max(map(odds, every + alone), default=0.0)
    scale = (2 ** 24 - 1) / top if top else 1.0

    def weight(p):
        return min(max(1, odds(p) * scale), 2 ** 24 - 1)

    return ([weight(p) for p in alone], [weight(p) for p in every], {k: weight(p) for k, p in given.items()},
            {k: weight(p) for k, p in unsure.items()}, 0.51 + 4e-15 * scale)


NEAR_HALF = [
    "error(0.4) D0 L0 ^ D0\nerror(0.5) D0\nerror(0.5) D0 L0\nerror(0.4) D0 ^ D0 L0\n",
    "error(0.4) D0 ^ D0 L0\nerror(0.01) D0\nerror(0.5) D0 L0\nerror(0.5) D0\nerror(0.4) D0\n",
    "error(0.5) D1\nerror(0.5) D0 ^ D1\n", "error(0.4) D1\nerror(0.5) D1 L0 ^ D1\nerror(0) D0\n"]


@pytest.mark.parametrize("native", [True, False])
def test_weights_at_rates_near_one_half(native):
    """Exact fractions give the weights, also where 1 - 2 P loses all its digits in a float."""
    rng = random.Random(31)
    texts = list(NEAR_HALF)
    for _ in range(400):
        rates = rng.choice([[0.5], [0.5, 0.4], [0.5, 0.4999999, 0.01], [0.499999999999, 0.4999999, 0.4],
                            [0.5, 0.499999999999, 0.4999999, 0.4, 0.1, 0.001]])
        lines = _random_text(rng, rng.randint(2, 5), rng.randint(1, 2), rng.randint(1, 8)).splitlines()
        texts.append("\n".join(f"error({rng.choice(rates)}){x[x.index(')') + 1:]}" if x[0] == "e" else x
                               for x in lines) + "\n")
    if native:
        _kernel(_correlated_graph(read_split_text(PINNED)))    # skips without the extension
    pairs = 0
    for text in texts:
        split = read_split_text(text)
        events = np.array(list(itertools.product((0, 1), repeat=split.num_detectors)), dtype=np.uint8)
        if native:
            graph = _correlated_graph(split)
            _check_kernel(graph, events)
        else:
            with _backend._without_native():
                graph = _correlated_graph(split)
        alone, weight, given, unsure, room = _exact_weights(split, graph)
        assert np.abs(graph.alone - alone).max(initial=0) <= room, text
        assert np.abs(graph.weight - weight).max(initial=0) <= room, text
        f = np.repeat(np.arange(graph.num_edges), np.diff(graph.ptr)).tolist()
        assert len(f) == len(given)
        for x, e, one, two in zip(f, graph.partner.tolist(), graph.given.tolist(), graph.unsure.tolist()):
            assert abs(one - given[x, e]) <= room and abs(two - unsure[x, e]) <= room, text
            pairs += 1
        for w, most in ((graph.set_weight, 2 ** 30), (graph.error_weight, 2 ** 30), (graph.given, 2 ** 24)):
            assert ((w >= 1) & (w < most)).all()
    assert pairs > 1000


def test_predictions_at_rates_near_one_half():
    graphs = [_correlated_graph(read_split_text(text)) for text in NEAR_HALF]
    assert graphs[2].alone.tolist() == graphs[2].weight.tolist() == [1, 1]
    assert _TwoPassMatching(graphs[3]).decode(np.array([[0, 1]])).tolist() == [[1]]
    assert _TwoPassMatching(graphs[0]).decode(np.array([[1], [0]])).shape == (2, 1)


@pytest.mark.parametrize("native", [True, False])
def test_the_decoder_object(native, monkeypatch):
    """Copies, the shape and the values of the detections, and the counts after a call."""
    split = read_split_text("error(0.1) D0 D1 L0\nerror(0.1) D1 ^ D0\nerror(0.1) D2 D3 L0\nerror(0.1) D0 D1 D2\n")
    graph = _correlated_graph(split)
    if native:
        decoder = _kernel(graph)
    else:
        monkeypatch.setattr(_backend, "_native", lambda: None)
        decoder = _TwoPassMatching(graph)
        assert decoder.tables is None
    assert decoder.num_left_out == 1
    events = np.array([[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=np.uint8)
    want = decoder.decode(events)
    assert want[2].tolist() == [1] and want[1].tolist() == [0]
    assert (decoder.num_unmatched, decoder.num_limited) == (1, 0)
    for same in (copy.deepcopy(decoder), copy.copy(decoder), pickle.loads(pickle.dumps(decoder))):
        assert (same.tables is None) == (decoder.tables is None)
        assert np.array_equal(same.decode(events), want) and same.num_unmatched == 1
    others = [events.astype(bool), events.tolist(), np.asfortranarray(events), (events * 6).view(bool),
              events.astype(float), events * 3.5, events + 2, np.where(events, 255, 254).astype(np.uint8)]
    for kind in "bhilqBHILQ":
        others += [events.astype(kind), (events + 2).astype(kind), (events * 3 + 4).astype(kind)]
    others += [events.astype(np.int64) - 2, np.where(events, -1, 256), np.where(events, 257, 2 ** 40),
               events.astype(">i4"), events.astype(np.uint64) + np.uint64(2 ** 63)]
    for other in others:
        for timed in (False, True):
            assert np.array_equal(decoder.decode(other, timed=timed), want)
    for zero in (events * 2, events * 0.5, events.astype(np.int64) * 256):
        assert not decoder.decode(zero).any() and decoder.num_unmatched == 0
    for wrong in (events[:, :1], events[:, :3], np.zeros((2, 5)), events[0]):
        with pytest.raises(ValueError, match="detections must have shape"):
            decoder.decode(wrong)
    decoder.decode(events[2:])
    assert decoder.num_unmatched == 0


@pytest.mark.parametrize("native", [True, False])
def test_detections_count_as_for_the_public_decoder(native, monkeypatch):
    pytest.importorskip("pymatching")
    from sdim.dem import DetectorErrorModel
    from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder

    circuit, _ = _generated("repetition_code:memory", 3, 2, 0.01, 1)
    public = MatchingDecoder().compile_decoder_for_dem(DetectorErrorModel.from_circuit(circuit))
    graph = _correlated_graph(split_circuit(circuit))
    if native:
        decoder = _kernel(graph)
    else:
        monkeypatch.setattr(_backend, "_native", lambda: None)
        decoder = _TwoPassMatching(graph)
    # One event each, whose answer is the same with and without correlations.
    values = np.eye(graph.num_detectors, dtype=np.int64)
    ones = decoder.decode(values)
    assert ones.any() and np.array_equal(ones, public.decode_shots(values))
    for value in (1, 2, 3, -1, -2, 255, 256, 257, 0.5, 1.5, 2.5, -1.5):
        for kind in ("b", "B", "h", "H", "i", "I", "q", "Q", "f", "d"):
            if kind not in "fd" and (value != int(value) or not np.iinfo(kind).min <= value <= np.iinfo(kind).max):
                continue
            block = (values * value).astype(kind)
            assert np.array_equal(decoder.decode(block), public.decode_shots(block)), (value, kind)
    raw = (values * 6).astype(np.uint8).view(bool)
    assert np.array_equal(decoder.decode(raw), ones)


@pytest.mark.parametrize("native", [True, False])
def test_the_shots_of_the_third_pass_are_counted(native, monkeypatch):
    monkeypatch.setattr(rule, "_LIMIT", 0)
    monkeypatch.setattr(rule, "_SMALL_LIMIT", 0)
    split = read_split_text(_random_text(random.Random(12), 10, 1, 40))
    graph = _correlated_graph(split)
    events = (np.random.default_rng(1).random((60, 10)) < 0.6).astype(np.uint8)
    corrections = _Corrections(graph)
    want = sum(_decode_shot(corrections, np.flatnonzero(x).tolist())[3] == 2 for x in events)
    assert want > 0
    if native:
        decoder = _kernel(graph)
    else:
        monkeypatch.setattr(_backend, "_native", lambda: None)
        decoder = _TwoPassMatching(graph)
    for timed in (False, True):
        decoder.decode(events, timed=timed)
        assert decoder.num_limited == want


def test_an_error_can_be_rarer_than_every_edge():
    graph = _correlated_graph(read_split_text("error(0.001) D0 ^ D1\nerror(0.1) D0\nerror(0.1) D1\n"))
    assert graph.weight.max() < 2 ** 24 <= graph.error_weight.max() == graph.set_weight.max()


def test_the_weight_without_partners_is_exact_for_one_partner_each():
    # Errors on e and one more edge each. The sum over all sets of errors gives P(e | no partner fired).
    text = ("error(0.1) D0 ^ D1\nerror(0.2) D0 ^ D2\nerror(0.05) D0\nerror(0.3) D1\nerror(0.1) D2\n"
            "error(0.2) D0 ^ D1\n")
    split = read_split_text(text)
    errors, joint, given = _parts(split), 0.0, 0.0
    for fired in itertools.product((0, 1), repeat=len(errors)):
        p = math.prod(q if x else 1 - q for x, (q, _) in zip(fired, errors))
        odd = [sum(x for x, (_, keys) in zip(fired, errors) if (d, 3, 0) in keys) % 2 for d in range(3)]
        given += p * (odd[1:] == [0, 0])
        joint += p * (odd == [1, 0, 0])
    assert _probabilities(split)[4][0] == pytest.approx(joint / given, rel=1e-12)


def test_both_passes_equal_brute_force():
    rng = random.Random(2)
    ties = none = changed = parallel = 0
    for _ in range(150):
        detectors = rng.randint(2, 6)
        while True:
            graph = _correlated_graph(read_split_text(_random_text(rng, detectors, 2, rng.randint(2, 7))))
            if graph.num_edges <= 12:
                break
        parallel += len(set(zip(graph.u.tolist(), graph.v.tolist()))) < graph.num_edges
        corrections = _Corrections(graph)
        covered = np.zeros(detectors + 1, dtype=bool)
        covered[graph.u] = covered[graph.v] = True
        for _ in range(8):
            events = [x for x in range(detectors) if rng.random() < 0.5]
            seen = [x for x in events if covered[x]]
            _, first, second, _ = _decode_shot(corrections, events)
            want, equal = _brute_force(graph, seen, graph.weight)
            assert first == want
            if want is None:
                none += 1
                assert second is None
                continue
            weight = _second_weights(graph, want)
            again, equal_again = _brute_force(graph, seen, weight)
            assert second == again
            ties += (equal > 1) + (equal_again > 1)
            changed += first != second
    assert min(ties, none, changed, parallel) > 20


def test_equal_lengths_go_to_the_second_sum():
    rng = random.Random(3)
    ties = 0
    for _ in range(60):
        graph = _correlated_graph(read_split_text(_random_text(rng, 4, 1, 5)))
        if graph.num_edges > 12:
            continue
        graph.tie = graph.tie & 1
        events = [x for x in range(4) if rng.random() < 0.6 and x in graph.u.tolist() + graph.v.tolist()]
        want, equal = _brute_force(graph, events, graph.weight)
        assert _Corrections(graph).find(events, graph.weight) == want
        ties += equal > 1
    assert ties > 5


def test_a_correlated_error_decides_a_tie():
    # The middle event of the lower line can go left or right at the same cost. The pair D1 D2 fired
    # together with the left edge.
    text = "error(0.01) D0 L0\nerror(0.01) D0\nerror(0.01) D1 D2\nerror(0.01) {} ^ D1 D2\n"
    for part, want in (("D0 L0", 1), ("D0", 0)):
        graph = _correlated_graph(read_split_text(text.format(part)))
        assert _decode_shot(_Corrections(graph), [0, 1, 2])[0].tolist() == [want]


def test_the_cases_of_the_rule():
    # An edge that never fires without another one, an error of three parts, an unsplit error, a part without
    # detectors, a part that occurs twice and a part that is on two parallel edges.
    text = ("error(0.1) D0 D1 ^ D2 D3\nerror(0.01) D0 D1 ^ D4 ^ D5\nerror(0.1) D0 D1 L0\nerror(0.2) D1 D2 D3\n"
            "error(0.1) L0\nerror(0.1) D4 D5 ^ D0 ^ D4 D5\nerror(0.3) D4\nerror(0.01) D5\n")
    graph = _correlated_graph(read_split_text(text))
    keys = _keys(graph)
    assert keys == [(0, 1, 0), (0, 1, 1), (0, 6, 0), (2, 3, 0), (4, 6, 0), (5, 6, 0)]
    assert graph.num_left_out == 1
    rows = [dict(zip(graph.partner[a:b].tolist(), graph.given[a:b].tolist()))
            for a, b in zip(graph.ptr, graph.ptr[1:])]
    assert rows[1] == rows[2] == {}
    assert sorted(rows[0]) == [3, 4, 5] and sorted(rows[4]) == [0, 5] and sorted(rows[5]) == [0, 4]
    # Without a reported partner the weight is that of P(e | none), which is P(e) for an edge without partners.
    assert _second_weights(graph, []).tolist() == graph.alone.tolist()
    assert graph.alone[[1, 2]].tolist() == graph.weight[[1, 2]].tolist()
    assert (graph.alone >= graph.weight).all() and graph.alone[3] > graph.weight[3]
    # The changes of several partners add up, whether the edge itself is reported or not.
    weight = _second_weights(graph, [0, 4, 5])
    w = graph.weight.tolist()
    assert weight[5] == max(1, rows[0][5] + rows[4][5] - w[5]) and weight[0] == max(1, rows[4][0] + rows[5][0] - w[0])
    assert _second_weights(graph, [0])[0] == graph.alone[0]
    assert _second_weights(graph, [0])[3] == rows[0][3] < w[3]
    assert (weight >= 1).all()


def test_the_set_up_is_fixed():
    """The integers of one model. They are the same on every platform."""
    assert _tie_numbers(4).tolist() == [57888, 28280, 1732, 63627]
    graph = _correlated_graph(read_split_text(PINNED))
    assert graph.weight.tolist() == [8885738, 7893633, 8306291, 7312518]
    assert graph.alone.tolist() == [16777215, 8303424, 8883590, 7891477]
    assert graph.partner.tolist() == [3, 2, 1, 0]
    assert graph.given.tolist() == [1, 1566547, 986382, 994261]
    assert graph.unsure.tolist() == [1, 2207512, 1689898, 1703909]
    assert graph.set_weight.tolist() == [8885738, 8304377, 9878562, 8885738, 7891477]
    assert graph.error_weight.tolist() == [8304377, 7891477, 8885738, 8885738, 9878562]


PINNED = ("error(0.001) D0 ^ D1 D2 L0\nerror(0.003) D0\nerror(0.002) D1 D2 L0\n"
          "error(0.002) D0 D1 ^ D2\nerror(0.004) D2\n")


def test_the_order_of_the_errors_does_not_matter():
    rng = random.Random(4)
    for _ in range(20):
        lines = _random_text(rng, 6, 2, 12).splitlines()
        graph = _correlated_graph(read_split_text("\n".join(lines)))
        rng.shuffle(lines)
        _same(graph, _correlated_graph(read_split_text("\n".join(lines))))


def _same(a, b):
    for name in ("u", "v", "observables", "weight", "tie", "alone", "ptr", "partner", "given", "unsure", "set_ptr",
                 "set_edge", "set_weight", "error_ptr", "error_target", "error_weight"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


def test_models_without_edges():
    for text in ("detector D2\nlogical_observable L0\n", "error(0.1) L0\ndetector D2\n", "error(0.1) D0 D1 D2 L0\n"):
        graph = _correlated_graph(read_split_text(text))
        assert graph.num_edges == 0
        assert _decode_shot(_Corrections(graph), [0, 1])[0].tolist() == [0]
        assert _second_weights(graph, []).tolist() == []


def _generated(task, distance, rounds, p, shots):
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    circuit = stim.Circuit.generated(
        task, distance=distance, rounds=rounds, after_clifford_depolarization=p, after_reset_flip_probability=p,
        before_measure_flip_probability=p, before_round_data_depolarization=p).flattened()
    events = circuit.compile_detector_sampler(seed=5).sample(shots).astype(np.uint8)
    return from_stim(str(circuit)), events


def test_repetition_code_equals_brute_force():
    circuit, _ = _generated("repetition_code:memory", 3, 2, 0.01, 1)
    graph = _correlated_graph(split_circuit(circuit))
    assert graph.num_edges <= 16
    corrections = _Corrections(graph)
    for syndrome in range(1 << graph.num_detectors):
        events = [x for x in range(graph.num_detectors) if syndrome >> x & 1]
        _, first, second, _ = _decode_shot(corrections, events)
        assert first == _brute_force(graph, events, graph.weight)[0]
        assert second == _brute_force(graph, events, _second_weights(graph, first))[0]


CODES = [("surface_code:rotated_memory_z", 3, 3, 0.02), ("surface_code:rotated_memory_x", 5, 2, 0.01),
         ("surface_code:unrotated_memory_z", 3, 2, 0.02), ("repetition_code:memory", 7, 5, 0.03)]


@pytest.mark.parametrize("task, distance, rounds, p", CODES)
def test_same_graph_without_the_extension(task, distance, rounds, p):
    circuit, _ = _generated(task, distance, rounds, p, 1)
    graph = _correlated_graph(split_circuit(circuit))
    with _backend._without_native():
        _same(graph, _correlated_graph(split_circuit(circuit)))


@pytest.mark.parametrize("task, distance, rounds, p", CODES)
def test_least_weights_equal_pymatching(task, distance, rounds, p):
    """Both passes flip the events with the least weight that PyMatching finds for the same weights."""
    pymatching = pytest.importorskip("pymatching")
    circuit, events = _generated(task, distance, rounds, p, 60)
    graph = _correlated_graph(split_circuit(circuit))
    corrections = _Corrections(graph)
    changed = 0
    for shot in events:
        fired = np.flatnonzero(shot).tolist()
        _, first, second, _ = _decode_shot(corrections, fired)
        weight = _second_weights(graph, first)
        changed += first != second
        for edges, w in ((first, graph.weight), (second, weight)):
            assert _flipped(graph, edges) == fired
            matching = pymatching.Matching()
            for u, v, x in zip(graph.u.tolist(), graph.v.tolist(), w.tolist()):
                if v == graph.num_detectors:
                    matching.add_boundary_edge(u, weight=x)
                else:
                    matching.add_edge(u, v, weight=x)
            syndrome = shot[:matching.num_detectors]
            assert matching.decode(syndrome, return_weight=True)[1] == w[edges].sum()
    # The parts of an error of the repetition code are often on the same path.
    assert changed or task.startswith("repetition")


def _cheapest_sets(graph):
    """The least weight of a set of errors for every set of targets, by Dijkstra's algorithm over all of them."""
    errors = [(sum(1 << t for t in graph.error_target[a:b].tolist()), w)
              for a, b, w in zip(graph.error_ptr, graph.error_ptr[1:], graph.error_weight.tolist())]
    dist, heap = {0: 0}, [(0, 0)]
    while heap:
        d, x = heapq.heappop(heap)
        if d > dist[x]:
            continue
        for flips, w in errors:
            if d + w < dist.get(x ^ flips, math.inf):
                dist[x ^ flips] = d + w
                heapq.heappush(heap, (d + w, x ^ flips))
    return dist


def _split_cost(errors, single, edges):
    """The least weight of a partition of the edges into sets of errors, by trying all partitions."""
    if not edges:
        return 0
    first, best = edges[0], single[edges[0]] + _split_cost(errors, single, edges[1:])
    for size in range(1, len(edges)):
        for others in itertools.combinations(edges[1:], size):
            if (first, *others) in errors:
                rest = [e for e in edges if e not in (first, *others)]
                best = min(best, errors[first, *others] + _split_cost(errors, single, rest))
    return best


def test_the_search_finds_the_cheaper_class():
    """Shots of at most 8 events are searched whole. The answer is the class with the cheapest set of errors."""
    rng = random.Random(10)
    searched = second_wins = 0
    for _ in range(250):
        graph = _correlated_graph(read_split_text(_random_text(rng, rng.randint(3, 6), 2, rng.randint(4, 14))))
        if not graph.num_edges:
            continue
        corrections, nd = _Corrections(graph), graph.num_detectors
        cheapest = _cheapest_sets(graph)
        errors = {tuple(graph.set_edge[a:b].tolist()): w
                  for a, b, w in zip(graph.set_ptr, graph.set_ptr[1:], graph.set_weight.tolist())}
        single = [errors.get((e,), w) for e, w in enumerate(graph.alone.tolist())]
        for _ in range(12):
            events = [x for x in range(nd) if rng.random() < 0.5 and corrections.around[x]]
            prediction, first, second, way = _decode_shot(corrections, events)
            if first is None:
                assert not prediction.any() and way == 0
                continue
            answers, costs = [], []
            for edges in (first, second):
                observables = (graph.observables[edges].sum(axis=0) % 2).tolist()
                target = sum(1 << x for x in events) + sum(x << (nd + k) for k, x in enumerate(observables))
                answers.append(observables)
                split = _split_cost(errors, single, edges)
                assert corrections.errors.split_cost(edges) == split
                costs.append(min(cheapest.get(target, math.inf), split))
            assert way == (answers[0] != answers[1])
            assert prediction.tolist() == answers[costs[1] < costs[0]]
            searched += way
            second_wins += way and costs[1] < costs[0]
    assert searched > 100 and second_wins > 30


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_z", "surface_code:rotated_memory_x"])
def test_one_error_never_fails_at_distance_3(task):
    circuit, _ = _generated(task, 3, 3, 0.001, 1)
    graph = _correlated_graph(split_circuit(circuit))
    nd = graph.num_detectors
    flips = np.zeros((len(graph.error_weight), nd + 1), dtype=np.uint8)
    flips[np.repeat(np.arange(len(flips)), np.diff(graph.error_ptr)), graph.error_target] = 1
    assert np.array_equal(_TwoPassMatching(graph).decode(flips[:, :nd].copy()), flips[:, nd:])


def test_the_third_pass_decides_at_the_limit(monkeypatch):
    monkeypatch.setattr(rule, "_LIMIT", 0)
    monkeypatch.setattr(rule, "_SMALL_LIMIT", 0)
    rng = random.Random(11)
    third = 0
    for _ in range(100):
        graph = _correlated_graph(read_split_text(_random_text(rng, 6, 2, 14)))
        corrections = _Corrections(graph)
        for _ in range(10):
            events = [x for x in range(6) if rng.random() < 0.5]
            prediction, first, _, way = _decode_shot(corrections, events)
            if way == 2:
                edges = corrections.find(events, _second_weights(graph, first, unsure=True))
                assert prediction.tolist() == (graph.observables[edges].sum(axis=0) % 2).tolist()
                third += 1
    assert third > 20


def _kernel(graph):
    decoder = _TwoPassMatching(graph)
    if decoder.native is None:
        pytest.skip("sdim._native is not built")
    assert decoder.tables is not None
    return decoder


def _check_kernel(graph, events):
    """The kernel gives the reference's prediction and edges of the first pass. Returns the shots with ties."""
    decoder, corrections = _kernel(graph), _Corrections(graph)
    predictions, first = decoder._decode(events, True)
    assert np.array_equal(predictions, decoder.decode(events))
    _, status, _, _, _, way, extra = decoder.native.correlated_match(decoder.tables, events, False, False)
    for shot, prediction, edges, code, got in zip(events, predictions, first, status.tolist(), way.tolist()):
        want, one, _, how = _decode_shot(corrections, np.flatnonzero(shot).tolist())
        assert prediction.tolist() == want.tolist()
        assert edges == one
        assert got == how
        assert code == (one is None)
    return np.count_nonzero(extra)


@pytest.mark.parametrize("tie_bits", [16, 1, 0])
def test_kernel_equals_the_reference_on_random_graphs(tie_bits):
    """Few tie bits make many ties, and the kernel finds the least sum of 2^e among answers of the same length."""
    rng = random.Random(7 + tie_bits)
    ties = shots = 0
    for _ in range(150):
        detectors = rng.randint(1, 14)
        graph = _correlated_graph(read_split_text(_random_text(rng, max(detectors, 2), 2, rng.randint(1, 30))))
        graph.tie = graph.tie & ((1 << tie_bits) - 1)
        events = np.array([[rng.random() < 0.5 for _ in range(graph.num_detectors)] for _ in range(12)], dtype=np.uint8)
        ties += _check_kernel(graph, events)
        shots += len(events)
    assert ties < 5 if tie_bits == 16 else 5 < ties < shots


@pytest.mark.parametrize("limit, whole", [(0, 0), (3, 20), (40, 2 ** 14)])
def test_kernel_equals_the_reference_at_the_limit(limit, whole, monkeypatch):
    """Both count the states of a search in the same order."""
    monkeypatch.setattr(rule, "_LIMIT", limit)
    monkeypatch.setattr(rule, "_SMALL_LIMIT", whole)
    rng = random.Random(12)
    ways = np.zeros(3, dtype=int)
    for _ in range(120):
        graph = _correlated_graph(read_split_text(_random_text(rng, rng.randint(6, 16), rng.randint(1, 3), 40)))
        events = np.array([[rng.random() < 0.6 for _ in range(graph.num_detectors)] for _ in range(8)], dtype=np.uint8)
        _check_kernel(graph, events)
        decoder = _kernel(graph)
        ways += np.bincount(decoder.native.correlated_match(decoder.tables, events, False, False)[5], minlength=3)
    assert ways[2] > 10 and (limit == 0 or ways[1] > 100)


# The fired detectors of eight shots that a search decides and of four that need the third pass, which few shots
# do. They are written out because Stim can give other shots for a seed on another machine.
_SEARCHED = [
    [26, 27, 32, 40, 57, 63, 67, 68], [1, 4, 20, 63, 69, 70, 78, 101], [54, 69, 72, 86, 87, 89, 92, 106],
    [35, 52, 56, 71, 74, 75, 88, 92, 94], [16, 22, 26, 39, 41, 45, 57, 65, 105],
    [25, 26, 37, 48, 61, 65, 71, 72, 107], [37, 40, 44, 61, 68, 69, 72, 73, 77, 92],
    [4, 8, 10, 24, 43, 73, 77, 90, 97, 116], [4, 26, 27, 41, 50, 51, 57, 64, 80, 81, 89, 92, 95, 113],
    [6, 31, 39, 40, 43, 44, 52, 55, 63, 69, 76, 77, 79, 86, 87],
    [2, 23, 30, 31, 40, 46, 50, 54, 56, 63, 66, 71, 81, 83, 85, 88, 111],
    [14, 18, 30, 42, 43, 44, 48, 60, 65, 69, 71, 72, 73, 81, 84, 94, 100],
]


def test_kernel_equals_the_reference_on_noisy_codes():
    """Many searches, some of them cut off."""
    circuit, events = _generated("surface_code:rotated_memory_z", 5, 5, 0.012, 250)
    for shot, fired in zip(events, _SEARCHED):
        shot[:] = 0
        shot[fired] = 1
    graph = _correlated_graph(split_circuit(circuit))
    assert _check_kernel(graph, events) < 3
    decoder = _kernel(graph)
    ways = np.bincount(decoder.native.correlated_match(decoder.tables, events, False, False)[5], minlength=3)
    assert ways[1] > 5 and ways[2] > 0


@pytest.mark.parametrize("task, distance, rounds, p", CODES + [("surface_code:rotated_memory_z", 7, 7, 0.005),
                                                               ("repetition_code:memory", 25, 10, 0.02)])
def test_kernel_equals_the_reference_on_codes(task, distance, rounds, p):
    circuit, events = _generated(task, distance, rounds, p, 40)
    assert _check_kernel(_correlated_graph(split_circuit(circuit)), events) < 3


def test_own_matching_equals_networkx():
    nx = pytest.importorskip("networkx")
    rng = random.Random(21)
    without = 0
    for _ in range(1500):
        k, top = rng.randint(1, 16), rng.choice([1, 3, 10, 1000, 2 ** 70])
        far = rng.choice([0, 0.3, 1])
        out = [rng.randint(1, 2 * top) if rng.random() < far else None for _ in range(k)]
        pairs = [{} for _ in range(k)]
        graph = nx.Graph()
        graph.add_nodes_from(range(2 * k))
        share, big = rng.choice([0.2, 0.5, 1]), 2 ** 90
        for i in range(k):
            if out[i] is not None:
                graph.add_edge(i, k + i, weight=big - out[i])
            for j in range(i):
                graph.add_edge(k + i, k + j, weight=big)
                if rng.random() < share:
                    pairs[i][j] = pairs[j][i] = rng.randint(1, top)
                    graph.add_edge(i, j, weight=big - pairs[i][j])
        want = nx.max_weight_matching(graph, maxcardinality=True)
        got = _Matching(pairs, out).partner
        assert (got is None) == (len(want) < k)
        if got is None:
            without += 1
            continue
        assert sorted(x for pair in got for x in pair if x is not None) == list(range(k))
        assert (sum(out[i] if j is None else pairs[i][j] for i, j in got)
                == sum(big - graph[i][j]["weight"] for i, j in want))
    assert 100 < without < 1000


@pytest.mark.parametrize("limit", [2, 6, 512])
def test_kernel_equals_the_reference_with_errors_on_many_detectors(limit, monkeypatch):
    """The kernel names an error on five detectors or more by its number. Here one has the number after all nodes."""
    # With a low limit a wrong bound shows in the number of states.
    monkeypatch.setattr(rule, "_LIMIT", limit)
    monkeypatch.setattr(rule, "_SMALL_LIMIT", limit)
    rng = random.Random(22)
    models = 0
    while models < 150:
        detectors = rng.randint(6, 10)
        lines = ["logical_observable L0"]
        for _ in range(rng.randint(20, 40)):
            nodes = [rng.sample(range(detectors), rng.choice([1, 2, 2])) for _ in range(rng.randint(1, 5))]
            parts = [" ".join([f"D{x}" for x in part] + ["L0"] * (rng.random() < 0.3)) for part in nodes]
            lines.append(f"error({rng.choice([0.01, 0.02, 0.1])}) " + " ^ ".join(parts))
        graph = _correlated_graph(read_split_text("\n".join(lines) + "\n"))
        rows = np.split(graph.error_target, graph.error_ptr[1:-1])
        many = [m for m, row in enumerate(rows) if (row < graph.num_detectors).sum() > 4 and m > detectors]
        if not many:
            continue
        models += 1
        # Detectors that no error flips change the numbers of the nodes and not those of the errors.
        graph = _correlated_graph(read_split_text("\n".join([*lines, f"detector D{rng.choice(many) - 2}"]) + "\n"))
        events = np.zeros((8, graph.num_detectors), dtype=np.uint8)
        events[:, :detectors] = [[rng.random() < 0.6 for _ in range(detectors)] for _ in range(8)]
        _check_kernel(graph, events)


def _sampled(split, shots, seed):
    """Detections of a split model, from numpy's generator and not from Stim's, which can change."""
    rng = np.random.default_rng(seed)
    out = np.zeros((split.num_detectors + split.num_observables, shots), dtype=np.uint8)
    first, last = split.part_ptr[split.error_ptr[:-1]], split.part_ptr[split.error_ptr[1:]]
    for p, a, b in zip(split.probability.tolist(), first.tolist(), last.tolist()):
        fired = np.flatnonzero(rng.random(shots) < p / 2)
        for t in split.target[a:b].tolist():
            out[t, fired] ^= 1
    return out[:split.num_detectors].T.copy()


def _digest(predictions, ways):
    rows = [np.asarray(x).astype("<i8").tobytes() for x in (predictions, ways)]
    return hashlib.sha256(b"".join(rows)).hexdigest()[:16]


@pytest.mark.parametrize("distance, p, shots, want", [
    (3, 0.01, 20000, "96fab21cad477052"), (5, 0.01, 10000, "b1ffd5f10549e47b"),
    (7, 0.008, 4000, "820d71963a8ef817"), (11, 0.005, 800, "2aff0a0664be3343")])
def test_answers_are_those_of_a_program_of_its_own(distance, p, shots, want):
    """
    The digests are of the predictions, and of how each shot was decided, by a separate program for the same rule. The
    kernel and the reference in this module were once wrong in the same way.
    """
    split = split_circuit(_generated("surface_code:rotated_memory_z", distance, distance, p, 1)[0])
    decoder = _kernel(_correlated_graph(split))
    masks, status, _, _, _, way, _ = decoder.native.correlated_match(
        decoder.tables, _sampled(split, shots, distance), False, False)
    assert not status.any()
    assert _digest(masks, way) == want


@pytest.mark.parametrize("distance, p, shots, few, want", [
    (3, 0.01, 20000, 2000, "9975c4a17f481e7a"),
    (5, 0.01, 10000, 200, "25c7fb434a9b3fb4"),
    (7, 0.008, 4000, 40, "77af6689828af86d"),
    (11, 0.005, 800, 4, "44fc9e3377f98525")])
def test_the_python_path_gives_the_answers_of_that_program(distance, p, shots, few, want):
    """The same shots, as many as Python solves in a few seconds. This runs with and without the extension."""
    split = split_circuit(_generated("surface_code:rotated_memory_z", distance, distance, p, 1)[0])
    corrections = _Corrections(_correlated_graph(split))
    found = [_decode_shot(corrections, np.flatnonzero(shot).tolist())
             for shot in _sampled(split, shots, distance)[:few]]
    assert _digest([out[0] for out, _, _, _ in found], [way for _, _, _, way in found]) == want


def test_a_large_shot_takes_little_memory():
    """
    A shot of 785 events at d = 21. Its pairings are too many for a list, and exact integers would take many
    gigabytes, so without the extension it is an error.
    """
    pytest.importorskip("stim")
    _kernel(_correlated_graph(read_split_text(PINNED)))    # skips without the extension
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    done = subprocess.run([sys.executable, "-c", _LARGE % LARGE_SHOT], env=env, capture_output=True, text=True,
                          timeout=600, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["solved", "2", "refused"]


_LARGE = '''
import base64
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
except (ImportError, ValueError, OSError):
    pass    # not on this platform
import numpy as np
import stim
from sdim import _backend
from RULE import _TwoPassMatching, _correlated_graph
from sdim._graphlike import split_circuit
from sdim.stim_io import from_stim

p = 0.005
circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z", distance=21, rounds=21, after_clifford_depolarization=p,
    after_reset_flip_probability=p, before_measure_flip_probability=p, before_round_data_depolarization=p)
graph = _correlated_graph(split_circuit(from_stim(str(circuit.flattened()))))
shot = np.unpackbits(np.frombuffer(base64.b85decode(%r), dtype=np.uint8))[None, :graph.num_detectors]
assert shot.sum() == 785
decoder = _TwoPassMatching(graph)
_, status, _, _, _, _, extra = decoder.native.correlated_match(decoder.tables, shot, False, False)
print("solved" if status[0] == 0 else "left", extra[0])
with _backend._without_native():
    try:
        _TwoPassMatching(graph).decode(shot)
    except RuntimeError as error:
        assert "785 detection events" in str(error) and "C++ extension" in str(error)
        print("refused")
'''.replace("RULE", rule.__name__)

LARGE_SHOT = (
    '000005C{MO00000002M$00000000080RTb*00aO40ssJD004{t0001h00IC200006E`T7)000mS5C8xG00000002M$8vp<R000C4000sI0YC'
    'r-fB;7r1As&T0000000000AOHvffB*pi000aS000000000W06+jR00;m;00IC20000106+i&0F(d%08{_~0ssI25C8xm00062AOQdX000020'
    'Du5M01N;C5C8xG2mv7m00I~Q00000fB*mp00JTc004jj24DaN5C8-K7y<wQAb<b>KmY;|00htg0e}Dy0001J0w4e&06>5M000C401P+)AV2~'
    'LF#y280006200<BO06+*KEC36z02mNJ0YC^K06+i`002M$00000KmY&$2n+%MAP@lo002M$U;qF>009I501yfQ02lzk0000000ck)01yBG00'
    '0005C8x`01yBG0Duqx7ytkO00jU50tf&A000aC00c+?00IC21ONyD0LUN!000001^^Hk0{{RJ00KY&01zMm00000004jhGynhq2nZ+uK?nc<'
    '07!xW5C8xG0y+Qy00000ApignKo9@}0000$000625C8%K0ALb;0{{RpAOQdX00000zyJsU00IC200;;I1ONa45I_I{2mk;83;@8u2m(Mb0R;'
    'dIhyVZp01^NY00000002M$000bt06-7`0RaF2AP4{&000000001h000000D%B-009630U!VY000000001h0ss&I0)PWzAOrvazz`S#0}uuwf'
    'M5Uu000mG004jh000621P}ni000mMK!6AUfB*mh0RVs?03ZMc34j7`fC3l*3?cvk0000406+i$0000$006)M3<4klmOumm000C)05AfC0000'
    '0000IMz!(5S000aC6ajz?Bmn>b000C4000O9gaBA@01N;C06+i$0001h0000000IO601yBoAOTPS2mnC<06+j1Apo7=01^NI2rvW&00aOGqW'
    '}O*AOrveC;$K;000000000;0RR91000mG0Du4h000I602m1XK)3(^gdhL_000>R0CFb)fV%)AFaQJq001BWz@P{K004j?1W*9L03rYYfIt8M'
    '004jh0RR9%Fa`hsKmY&&KmY;&0wMqa1^@s+00N8v0RSMtfCB&q3_!sY5CEV6CIA3{Z~y?{000001ONa)0RR9n0006&000OAfB+N(03ZSb0=N'
    'hw5C8xY000C50KfnM03ZMW00000001CBKmY;&0000A00aO4000I60T2)%0{{U4000001Ox!Ezyd%30ssL4fB*mh5C8yx0000Y002M;002N20'
    '08C!2mlxW0000003d(^011cz1ONaC2mk;803-kazyJV1000000000000ANZ03ZMW000C)0000101N;CzyLrDfB?b>002M$000313=#$~C}3a'
    '!002OM002M$000000001h1c3km0096100IC&P!Iq')


def test_set_up_gives_the_same_bytes_without_the_extension():
    rng = random.Random(8)
    models = [read_split_text(_random_text(rng, 8, 3, 25)) for _ in range(100)]
    models += [split_circuit(_generated(*code, 1)[0]) for code in CODES]
    models += [read_split_text("detector D2\n"),
               read_split_text("error(0) D0\nerror(0.5) D0 D1 ^ D1\nerror(0.5) D1\n")]
    if not hasattr(_backend._native(), "correlated_probabilities"):
        pytest.skip("sdim._native is not built")
    for split in models:
        with _backend._without_native():
            want = _probabilities(split)
        got = _probabilities(split)
        assert got[-1] == want[-1]
        for a, b in zip(got[:-1], want[:-1]):
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_same_answers_without_the_extension():
    circuit, events = _generated(*CODES[0], 100)
    graph = _correlated_graph(split_circuit(circuit))
    with _backend._without_native():
        decoder = _TwoPassMatching(graph)
        assert decoder.tables is None
        want = decoder.decode(events)
    assert np.array_equal(_kernel(graph).decode(events), want)


def test_kernel_refuses_wrong_arrays():
    graph = _correlated_graph(read_split_text(PINNED))
    decoder = _kernel(graph)
    make = decoder.native.correlated_tables
    masks = np.zeros(4, dtype=np.uint64)
    step = 1 << 16
    good = [3, graph.u, graph.v, graph.weight * step, graph.alone * step, masks, graph.ptr, graph.partner,
            graph.given * step, graph.unsure * step, graph.set_ptr, graph.set_edge, graph.set_weight, 1,
            graph.error_ptr, graph.error_target, graph.error_weight, 512, 1 << 14]
    make(*good)
    for k, bad in ((0, 2), (1, graph.u - 1), (2, graph.u), (3, graph.weight * 0), (3, graph.weight * 2 ** 20),
                   (4, graph.alone * 0), (4, graph.alone[:3]), (5, masks[:3]), (6, graph.ptr[::-1].copy()),
                   (7, graph.partner + 4), (8, graph.given * 0), (8, graph.given * step + 1),
                   (9, graph.unsure * 0), (9, graph.unsure[1:]), (10, graph.set_ptr[1:]), (11, graph.set_edge + 3),
                   (11, graph.set_edge[::-1].copy()), (12, graph.set_weight * 0), (12, graph.set_weight << 30),
                   (13, 0), (13, 65), (14, graph.error_ptr + 1), (15, graph.error_target - 1),
                   (16, graph.error_weight[1:]), (17, -1), (18, -1)):
        with pytest.raises(ValueError):
            make(*good[:k], bad, *good[k + 1:])
    with pytest.raises(ValueError):
        decoder.decode(np.zeros((2, 4), dtype=np.uint8))
