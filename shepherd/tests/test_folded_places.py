"""Which detectors of a short graph stand for the passes: the choice, its check, and shots next to idle detectors."""

import numpy as np
import pytest

pytest.importorskip("pymatching")

from sdim.dem import DetectorErrorModel, ErrorMechanism  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders import _folded  # noqa: E402
from shepherd.decoders._folded import NotFolded, sdim_native, union_find_edges  # noqa: E402
from test_folded_limits import make  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(sdim_native(), "decode_match_folded"),
                                reason="sdim._native without decode_match_folded")


def blocks(k, q=2, width=1, before=0, behind=0, idle=(), odd=(), loop=0, ends=True):
    """
    `k` passes of `width` detectors, with `before` and `behind` idle detectors around them. The columns
    `idle` have no edges. `odd` are (pass, probability) of passes with another weight, counted from the end when
    negative. `loop` further passes of another weight come before the passes.
    """
    n = before + (loop + k) * width + behind
    columns = [c for c in range(width) if c not in idle]
    lines = []
    for t in range(loop + k):
        p = 0.02 if t < loop else 0.03
        p = dict((loop + at % k, value) for at, value in odd).get(t, p)
        here = before + t * width
        if ends:
            lines.append((p, {here + columns[0]: 1}))
        for a, b in zip(columns[:-1], columns[1:]):
            lines.append((0.011, {here + a: 1, here + b: q - 1, n: 1}))
        if t + 1 < loop + k:
            flips = {n: 1} if width == 1 else {}
            lines += [(0.009, {here + c: 1, here + width + c: q - 1, **flips}) for c in columns]
    return DetectorErrorModel(q, n, 1, [ErrorMechanism(p, [line]) for p, line in lines])


def edges_of(model, k):
    return union_find_edges(Decoder.create("union_find").compile_decoder_for_dem(model(k)))


def places_hold(model, short, lo, hi, s):
    """By hand, on models that are really built: is [lo, hi) right for a graph of `short` passes?"""
    def around(edges, move=0):
        found = [[] for _ in range(edges.num_detectors)]
        for e in range(len(edges)):
            a, b = edges.ptr[e], edges.ptr[e + 1]
            line = (tuple((edges.det[a:b] + move).tolist()), tuple(edges.coef[a:b].tolist()),
                    tuple(edges.obs[e].tolist()), float(edges.value[e]))
            for t in edges.det[a:b].tolist():
                found[t].append(line)
        return found
    here, n = edges_of(model, short), model(short).num_detectors
    if not 0 <= lo < hi <= n:
        return False
    for more in (1, 2, 5):
        there = around(edges_of(model, short + more))
        if len(there) != n + more * s:
            return False
        for passes in range(more + 1):
            moved = around(here, passes * s)
            # The start only stands for itself, the end for the end, and the passes for passes anywhere.
            first, last = 0 if passes == 0 else lo, n if passes == more else hi
            if any(moved[t] != there[t + passes * s] for t in range(first, last)):
                return False
    return True


MODELS = {
    "plain": dict(width=3),
    "idle before": dict(width=2, before=30),
    "idle behind": dict(width=2, behind=30),
    "idle on both sides": dict(width=2, before=25, behind=40),
    "one before": dict(width=3, before=1),
    "idle column": dict(width=3, idle=(1,), before=20),
    "odd round at the start": dict(width=2, odd=((2, 0.05),), before=9),
    "odd round at the end": dict(width=2, odd=((-3, 0.05),), behind=9),
    "another loop": dict(width=2, loop=17, behind=20),
}


@pytest.mark.parametrize("name", MODELS)
def test_wrong_places_are_refused(name):
    """The start, the end and the period are off by some detectors or passes. None that is wrong passes."""
    def model(k):
        return blocks(k, **MODELS[name])
    short, s = 12, MODELS[name]["width"]
    compiled = Decoder.create("union_find").compile_decoder_for_dem(model(short))
    edges, longer = union_find_edges(compiled), edges_of(model, short + 1)
    period = _folded.find_period(edges, longer)
    lo, hi = _folded.repeated_detectors(edges, period, compiled._det_ptr, compiled._det_edge)
    assert hi - lo >= 6 * s and places_hold(model, short, lo, hi, s)
    n, right, wrong = edges.num_detectors, 0, 0
    starts = {0, 1, *range(max(lo - 2 * s - 1, 0), lo + 2 * s + 2), n - 9}
    stops = {n, n - 1, 8, *range(hi - 2 * s - 1, min(hi + 2 * s + 2, n + 1))}
    for a in starts:
        for b in stops:
            holds = places_hold(model, short, a, b, s)
            if _folded.certified(edges, period, a, b):
                assert holds, (a, b)
                right += 1
            wrong += not holds
    assert right and wrong
    # A wrong period is refused by the comparison with the model of one more pass, or by the places.
    first, m, _ = period
    for other in (period._replace(first=first - m), period._replace(first=first + 20 * m), period._replace(edges=m - 1),
                  period._replace(edges=m + 1), period._replace(edges=2 * m), period._replace(detectors=s + 1),
                  period._replace(detectors=s - 1), period._replace(detectors=2 * s)):
        if not 0 <= other.first < len(edges) or other.first + other.edges > len(edges):
            continue
        same = _folded._same(_folded.with_more_passes(edges, other, 1), longer)
        if same and _folded.certified(edges, other, lo, hi):
            assert _folded._same(_folded.with_more_passes(edges, other, 9), edges_of(model, short + 9)), other


def test_the_stretch_of_idle_detectors_is_not_the_passes():
    """The longest stretch of detectors with equal lists are the idle ones, before or behind the passes."""
    for around in (dict(before=300), dict(behind=300), dict(before=300, behind=300)):
        compiled = Decoder.create("union_find").compile_decoder_for_dem(blocks(12, width=2, **around))
        edges = union_find_edges(compiled)
        period = _folded.find_period(edges, edges_of(lambda k: blocks(k, width=2, **around), 13))
        lo, hi = _folded.repeated_detectors(edges, period, compiled._det_ptr, compiled._det_edge)
        begin = around.get("before", 0)
        assert begin <= lo < hi <= begin + 24 and hi - lo >= 16


@pytest.mark.parametrize("name", ["pymatching", "union_find"])
@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("before, behind", [(9, 0), (300, 0), (0, 300), (300, 300), (1, 40)])
def test_shots_next_to_idle_detectors(name, q, before, behind):
    """Neighbours in every pass and random shots, with events on the idle detectors too, as on the whole graph."""
    rng = np.random.default_rng(before + behind + q)
    for width, idle in ((1, ()), (4, ()), (3, (1,))):
        def model(k):
            return blocks(k, q, width, before, behind, idle)
        passes = 46
        whole = model(passes)
        size = whole.num_detectors
        rows = np.zeros((passes - 1 + 200, size), dtype=np.int64)
        for t in range(passes - 1):
            rows[t, before + t * width] = 1
            rows[t, before + (t + 1) * width] = q - 1
        lines = [np.array([(d, c) for d, c in m.generators[0].items() if d < size]) for m in whole.mechanisms]
        for row in rows[passes - 1:]:
            for j in np.flatnonzero(rng.random(len(lines)) < 0.03):
                row[lines[j][:, 0]] += rng.integers(1, q) * lines[j][:, 1]
        rows[-20:, rng.integers(size, size=20)] += np.eye(20, dtype=np.int64)
        rows %= q
        # Weights without ties, but for those of a line with itself.
        want = Decoder.create(name).compile_decoder_for_dem(whole).decode_shots(rows)
        got = make(model, passes, short=12, length=14, name=name).decode_shots(rows)
        assert np.array_equal(got, want)


def test_fitted_next_to_idle_detectors():
    for around in (dict(before=3000), dict(behind=3000)):
        def model(k):
            return blocks(k, 2, 4, **around)
        rows = np.random.default_rng(3).random((60, 4 * 160 + 3000)) < 0.02
        rows[:, :around.get("before", 0)] = False
        rows[:, around.get("before", 0) + 640:] = False
        for name, cls in (("pymatching", _folded.FoldedMatching), ("union_find", _folded.FoldedUnionFind)):
            decoder = Decoder.create(name)
            short = cls.fitted(lambda k: decoder.compile_decoder_for_dem(model(k)), 160, always=True)
            want = decoder.compile_decoder_for_dem(model(160)).decode_shots(rows)
            assert np.array_equal(short.decode_shots(rows), want)


def test_a_model_without_a_place_for_its_passes_is_refused(monkeypatch):
    monkeypatch.setattr(_folded, "certified", lambda *_: False)
    with pytest.raises(NotFolded, match="do not repeat"):
        make(lambda k: blocks(k, width=2), 60)


def near_ring(k, checks, off):
    """A ring of `checks` detectors a pass, whose two ways round differ in weight by about `off`."""
    p, n, lines = 0.02, k * checks, []
    for t in range(k):
        for a in range(checks):
            lines.append((p * (1 + off * (a < checks // 2)), {t * checks + a: 1, t * checks + (a + 1) % checks: 1,
                                                           **({n: 1} if a == 0 else {})}))
            if t + 1 < k:
                lines.append((p * (1 + off * ((a * 7 + 3) % 5)), {t * checks + a: 1, (t + 1) * checks + a: 1}))
    return DetectorErrorModel(2, n, 1, [ErrorMechanism(p, [line]) for p, line in lines])


@pytest.mark.parametrize("off", [1e-6, 1e-7])
def test_as_whole_where_weights_may_be_rounded(off):
    """
    The flat decoder rounds the weights of events that are some 64 edges apart, and may choose another class than
    with full weights. Further apart only the short graph would round them. With `as_whole` both are as flat.
    """
    passes, checks = 330, 6
    whole = Decoder.create("pymatching").compile_decoder_for_dem(near_ring(passes, checks, off))
    short = make(lambda k: near_ring(k, checks, off), passes, short=20, length=20, as_whole=True)
    rows = []
    for apart in (*range(52, 70), 90, 120, 131, 140, 170, 250):
        for a in range(checks):
            row = np.zeros(passes * checks, dtype=np.int64)
            row[31 * checks + a] = row[(31 + apart) * checks + (a + 3) % checks] = 1
            rows.append(row)
    rows = np.array(rows)
    assert np.array_equal(short.decode_shots(rows), whole.decode_shots(rows))


@pytest.mark.parametrize("seed", [2, 10])
def test_as_whole_where_only_the_flat_graph_rounds(seed):
    """One event some 64 edges from the only end, on a ring whose ways round differ by 1e-7 of a weight."""
    checks, passes, p = 4, 130, 0.02
    off = 1 + np.random.default_rng(seed).uniform(-1e-7, 1e-7, 2 * checks)

    def model(k):
        n, lines = k * checks, [(p, {0: 1})]
        for t in range(k):
            for a in range(checks):
                here = t * checks + a
                lines.append((p * off[a], {here: 1, t * checks + (a + 1) % checks: 1, **({n: 1} if a == 0 else {})}))
                if t + 1 < k:
                    lines.append((p * off[checks + a], {here: 1, here + checks: 1}))
        return DetectorErrorModel(2, n, 1, [ErrorMechanism(p, [line]) for p, line in lines])
    rows = np.eye(passes * checks, dtype=np.int64)[56 * checks:69 * checks]
    want = Decoder.create("pymatching").compile_decoder_for_dem(model(passes)).decode_shots(rows)
    short = make(model, passes, short=20, length=20, as_whole=True)
    assert np.array_equal(short.decode_shots(rows), want)
    # With the full weights one of them has another class, so the test does see the rounding.
    assert not np.array_equal(make(model, passes, short=20, length=20).decode_shots(rows), want)


def test_the_look_at_the_boundary_agrees_with_the_guard(monkeypatch):
    """
    On a very long model `as_whole` asks whether any shot of the whole graph can be rounded (`_stays_near`). Here it
    does so on short ones, where a ring has no boundary and a model with one end is too far from it.
    """
    monkeypatch.setattr(_folded, "_LEAST_PAST", 2 ** 62)
    test_as_whole_where_weights_may_be_rounded(1e-6)
    test_as_whole_where_only_the_flat_graph_rounds(2)

    def strip(k, checks=5):
        """Both sides of a strip are boundaries."""
        n, lines = k * checks, []
        for t in range(k):
            here = t * checks
            lines += [{here: 1, n: 1}, {here + checks - 1: 1}]
            lines += [{here + a: 1, here + a + 1: 1} for a in range(checks - 1)]
            lines += [{here + a: 1, here + checks + a: 1} for a in range(checks) if t + 1 < k]
        return DetectorErrorModel(2, n, 1, [ErrorMechanism(0.01, [line]) for line in lines])

    for model, near in ((strip, True), (lambda k: near_ring(k, 6, 1e-6), False)):
        short = make(model, 300, short=20, length=20, as_whole=True)
        assert short._stays_near() == near == (short._most_alike() == np.iinfo(np.int64).max)
        assert not near or not Decoder.create("pymatching").compile_decoder_for_dem(model(300))._guard()
