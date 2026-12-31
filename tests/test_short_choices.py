"""Full first-event tiles under a compact qubit lookup, compared with two oracles."""

import numpy as np
import pytest

from sdim import _backend
from sdim._frame_draws import FIRST
from sdim._frame_forward import ForwardPlan, ForwardShots, _Kinds, kind_of
from sdim._poisson_plan import FRAME_STREAM
from sdim._poisson_tables import choice_table, count_table
from tests._poisson_reference import Generator, choose
from tests.test_frame_table_rows import _pauli_rows

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="the short-choice loop is native")
_SEED = 71
_WIDTH = 513       # eligible at 6144 full shots


def _kind(table):
    return kind_of({"pauli_probs": table}, False, 2)


def _choices(case):
    if case in ("read_x", "read_z"):
        px, pz = (3, 26) if case == "read_x" else (26, 3)
        return [_kind({"X*": px / 4096, "X*Z*": 3 / 4096, "Z*": pz / 4096})]
    if case.startswith("biased"):
        p = {"biased001": 0.001, "biased002": 0.002, "biased01": 0.01}[case]
        return [_kind({"X*": p / 22, "X*Z*": p / 22, "Z*": p * 10 / 11})]
    left = _kind({"X": 1 / 8, "Z": 3 / 8})
    if case == "one":
        return [_kind({"X": 1 / 2})]
    if case == "uniform":
        return [_kind({"X": 1 / 4, "Z": 1 / 4})]
    if case == "unequal":
        return [_kind({"X": 3 / 32, "Z": 11 / 32, "XZ": 2 / 32})]
    if case == "mixed":
        return [left, _kind({"X": 3 / 8, "Z": 1 / 8})]
    if case == "rates":
        return [left, _kind({"X": 3 / 8, "Z": 1 / 16})]
    if case == "sparse":
        return [_kind({"X": 1 / 16384, "Z": 3 / 16384})]
    if case in ("eight", "sixteen"):
        # The three distinct nonidentity Paulis usually fit in four cells. Split
        # some masses into repeated rows to exercise a full word and its limit.
        n = 8 if case == "eight" else 16
        codes = (1, 2, 3, 1, 2, 3, 1, 3) * (n // 8)
        rows = tuple((b & 1, b >> 1, 0, 0) for b in codes)
        return [left._replace(rows=rows, weights=(3, 1) * (n // 2))]
    assert case in ("silent", "blocks")
    return [left]


def _plan(case, sites):
    # Qubit 0 responds to X, qubit 1 to Z between its two H gates.
    # Qubit 2 is quiet but has a different noise kind in group 0, so both
    # the gate group and its first kind are nonzero in the group under test.
    h, m = 5, 14
    gates = np.array([(h, 1, 0), (h, 1, 0), (m, 0, 0), (m, 1, 0)], np.int64)
    kinds = _Kinds(2)
    group, k = kinds.add(_kind({"Z": 1 / 1048576}))
    noise = np.empty((sites + 1, 5), np.int64)
    noise[0] = group, 1, 2, 0, k
    models = _choices(case)
    choose_kind = [kinds.add(kind) for kind in models]
    assert choose_kind == [(1, i + 1) for i in range(len(models))]
    for i in range(sites):
        group, k = choose_kind[i % len(models)]
        target = 0 if case in ("silent", "read_x") else 1 if case == "read_z" else i % 2
        noise[i + 1] = group, 1, target, 2, k

    # D0 = a, Dlast = a xor b and L0 = b. Each generator reaches at most two places.
    ends = np.ones(_WIDTH + 2, np.int64)
    ends[0], ends[-2], ends[-1] = 0, 3, 4
    frame = _backend._native().FrameForward(3, 2)
    frame.load(gates.ravel(), np.empty(0, np.int64), noise.ravel(), ends,
               np.array([0, 0, 1, 1], np.int64), np.ones(4, np.int64), _WIDTH)
    plan = ForwardPlan(3, 2, frame, None, kinds, frame.counts(len(kinds.kinds)))
    assert plan.shots == 64 and plan.widths == (_WIDTH, 1) and plan.make_table("places")
    blocks, entries = frame.parts()
    assert len(entries) == 1 + len(models)
    assert all(b[0] == FIRST + 1 and b[1] == 1 and not b[5] for b in blocks)
    assert all(b[2] == 1 and b[6] == (case != "rates") for b in blocks[:-1])
    assert blocks[-1][2] == 0 and sum(b[4] for b in blocks[:-1]) == sites
    assert any(b[3] > 0 for b in blocks) == (case == "blocks")
    return plan, models


def _oracle_tile(plan, models, case, tile):
    # Scalar choices from the original weights. The first accepted proposal
    # always occupies the source, including when its component is invisible.
    key = ForwardShots(plan, _SEED, (tile + 1) * 64, from_table=False).key
    tables = [choice_table(list(kind.weights)) for kind in models]
    cuts = {int(t) for t in tables[0].threshold if t}
    largest = max(kind.rate for kind in models)
    a = np.zeros(64, np.uint8)
    b = np.zeros(64, np.uint8)
    hidden = rejected = False
    for block, (_, _, group, first, size, _, _, _) in enumerate(plan.blocks):
        if group == 0:
            continue
        gen = Generator(key, FRAME_STREAM, plan.pairs * tile + block)
        head = gen.step()[0]
        counts = count_table(64 * size * largest)
        events = counts.first + sum(int(t) <= head for t in counts.thresholds)
        assert events >= 64
        assert (events * 2048 >= 64 * size) == (case != "sparse")
        seen = {}
        for i in range(0, events, 8):
            if i % 32 == 0:
                where = gen.step()
            sources, values = gen.step(), gen.step()
            for lane in range(min(8, events-i)):
                shot = (where[lane] >> (16 * ((i // 8) % 4))) & 63
                offset, share = divmod(sources[lane] * size, 1 << 64)
                gate = first + offset
                k = gate % len(models)
                kind = models[k]
                if share >= (kind.rate << 64) // largest:
                    rejected = True
                    continue
                target = 0 if case == "silent" else gate % 2
                bit = kind.rows[choose(tables[k], values[lane])][target]
                if (shot, gate) in seen:
                    hidden |= not seen[shot, gate] and bool(bit)
                    continue
                seen[shot, gate] = bit
                (a if target == 0 else b)[shot] ^= bit
    assert rejected == (case == "rates")
    if case == "silent":
        assert hidden and not b.any()
    short = len(models) == 1 and tables[0].bits <= 3 and len(cuts) <= 1 and case != "sparse"
    return a, b, short


@pytest.mark.parametrize("case,sites,short", [
    ("one", 11, True), ("uniform", 11, True), ("silent", 11, True),
    ("biased001", 4608, True), ("biased01", 512, True),
    ("biased002", 3071, True), ("biased002", 3072, True),
    ("biased001", 16384, True), ("biased01", 3150, True),
    ("blocks", 381, True), ("eight", 11, True),
    ("unequal", 11, False), ("mixed", 11, False), ("rates", 11, False),
    ("sixteen", 11, False), ("sparse", 16384, False),
])
def test_short_first_choices_match_scalar_tile_and_gates(case, sites, short):
    plan, models = _plan(case, sites)
    before = plan.native.bytes()
    a, b, eligible = _oracle_tile(plan, models, case, tile=1)
    assert eligible == short
    # Two partial tiles, then exactly `shots` whole ones after the partial
    # prefix. A later dense call starts in the middle of the second tile.
    shots = {"biased001": 12800, "sparse": 51200}.get(case, 6144)      # at least 12 events per site
    for first, count, packed in ((1, 64, False), (7, shots + 57, True), (109, 211, False)):
        args = plan, _SEED, first, count, packed
        expected = _pauli_rows(*args, table=False)
        det, obs = _pauli_rows(*args, table=True)
        for x, y in zip(expected, (det, obs), strict=True):
            np.testing.assert_array_equal(x, y)
        if first == 1:
            assert plan.native.bytes() == before
        elif packed:
            held = plan.native.bytes()
            assert 0 < held - before - 8*(sites + 1) <= 128     # one pair per source
            rows = slice(64-first, 128-first)
            np.testing.assert_array_equal(det[rows, 0], a)
            np.testing.assert_array_equal(det[rows, -1], a ^ b)
            np.testing.assert_array_equal(obs[rows, 0], b)
        else:
            assert plan.native.bytes() == held
