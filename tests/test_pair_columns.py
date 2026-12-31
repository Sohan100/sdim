"""Differential tests of the qubit frame lookup. Run against the candidate wheel.

    SDIM_REQUIRE_NATIVE=1 python -PB -m pytest -q -p no:cacheprovider test_pair_columns.py

The control runs the gates with the same RNG key and shot index. The cache size
distinguishes complete masks, one or two pairs, and the ordinary sets fallback.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from sdim import _backend
from sdim._frame_forward import ForwardPlan, ForwardShots, _Kinds


MINIMUM = 6144
LIMIT = 2 << 20


def _plan(width, *, obs=0, channel="2", sites=129, extra=False, split=False, rate=None):
    # The native input arrays keep very wide rows and the 2 MiB boundary cheap.
    # Each qubit has H, P, noise, P, H, M. In a binary frame either X or Z
    # flips its record and XZ cancels. Both qubits feed the last detector.
    h, p, m = 5, 7, 14
    gates = [(op, a, 0) for op in (h, p) for a in (0, 1)]
    where = len(gates)
    gates += [(op, a, 0) for op in (p, h, m) for a in (0, 1)]
    kinds = _Kinds(2)
    noise = np.empty((sites, 5), np.int64)
    for lo, hi in ([(0, 1024), (1024, sites)] if split else [(0, sites)]):
        i = int(lo > 0)
        if channel in ("first", "both", "cancel"):
            weights = {
                "first": {(1, 0, 0, 0): 0.017, (1, 1, 0, 0): 0.022},
                "both": {(1, 0, 0, 0): 0.009, (0, 0, 0, 1): 0.012, (1, 0, 1, 0): 0.008},
                "cancel": {(1, 0, 1, 0): 0.012, (1, 1, 1, 1): 0.016},
            }[channel]
            group, kind = kinds.noise({"pauli_probs": weights}, True)
            two = True
        else:
            two = channel == "2"
            prob = (0.002, 0.0024)[i] if split else (0.033 if rate is None else rate)
            group, kind = kinds.noise({"noise_channel": channel, "prob": prob}, two)
        noise[lo:hi] = group, where, i, (1-i if two else 0), kind

    # Zero sums pad the row. The final observable starts in a separate word.
    # D0 = A, Dlast = A xor B, and D1 or Llast = B.
    columns = {0: [0], width - 1: [0, 1], width + obs - 1 if obs else 1: [1]}
    if extra:
        columns[2] = [1]
    ends = np.zeros(width + obs + 1, np.int64)
    records = []
    for col, terms in sorted(columns.items()):
        ends[col + 1] = len(terms)
        records.extend(terms)
    np.cumsum(ends, out=ends)
    native = _backend._native()
    arrays = (np.asarray(gates, np.int64).ravel(), np.empty(0, np.int64), noise.ravel(),
              ends, np.asarray(records, np.int64), np.ones(len(records), np.int64), width)
    if native is None:
        counts = np.bincount(noise[:, 4], minlength=len(kinds.kinds)).tolist()
        plan = ForwardPlan(2, 2, None, arrays, kinds, counts)
    else:
        frame = native.FrameForward(2, 2)
        frame.load(*arrays)
        plan = ForwardPlan(2, 2, frame, None, kinds, frame.counts(len(kinds.kinds)))
    assert plan.widths == (width, obs) and plan.make_table("places")
    if native is None:
        blocks = plan.blocks
        # The Numba table maps the four generators of every two-qubit
        # event to the same padded detector and observable positions.
        table = plan.kernel_arrays().table
        assert table[3].shape == (sites, 4)
        assert np.array_equal(table[-1][:, 0], np.arange(sites))
    else:
        blocks, _ = frame.parts()
    assert {b[2] for b in blocks} == {0} and sum(b[4] for b in blocks) == sites
    if split:
        assert any(b[3] and not b[6] for b in blocks)
    return plan


def _draw(plan, table, *, first=0, n=MINIMUM, packed=True, seed=5321, barrier=None):
    stream = ForwardShots(plan, seed, first+n, from_table=table)
    stream.next(first)
    rows = tuple(np.full((n, (w+7)//8 if packed else w), 0xA5, np.uint8) for w in plan.widths)
    if barrier is not None:
        barrier.wait(timeout=30)
    stream.fill(stream.next(n), rows, packed, threads=1)
    return rows


def _same(a, b):
    for x, y in zip(a, b, strict=True):
        assert x.dtype == y.dtype == np.uint8 and np.array_equal(x, y)


def _column(rows, col, packed):
    if packed:
        return (rows[:, col//8] >> (col % 8)) & 1
    return rows[:, col]


def _retained(plan):
    if plan.native is not None:
        return plan.native.bytes()
    return sum(arr.nbytes for arr in plan.kernel_arrays().table)


def _exercise(plan, *, cancel=False):
    before = _retained(plan)
    for first, n, packed, seed in ((1, plan.shots, True, 41), (0, MINIMUM, True, 43),
                                   (17, 2 * plan.shots + 53, False, 45)):
        opts = dict(first=first, n=n, packed=packed, seed=seed)
        expected = _draw(plan, False, **opts)
        result = _draw(plan, True, **opts)
        _same(expected, result)
        if seed == 41:      # two partial tiles, no lookup credit
            assert _retained(plan) == before
        elif seed == 43:
            held = _retained(plan)
            assert result[0].any()
        else:
            assert _retained(plan) == held
        det, obs = result
        a = _column(det, 0, packed)
        b = _column(obs, plan.widths[1]-1, packed) if plan.widths[1] else _column(det, 1, packed)
        z = _column(det, plan.widths[0]-1, packed)
        assert np.array_equal(a ^ b, z)
        if cancel:
            assert not z.any()
            if seed == 43:
                assert a.any() and b.any()
    delta = held - before
    assert 0 <= delta <= LIMIT
    return delta


def _lookup(delta, sites, words):
    # Only the native plan publishes an additional lookup after first use.
    if not _backend.native_available() or not words:
        assert delta == 0
    else:
        # A single group needs a descriptor in addition to its payload.
        assert 0 < delta - 8*sites*words <= 32, (delta, sites, words)


@pytest.mark.parametrize("width,obs,words", [
    (4096, 1, 2),      # the observable is at bit 4096
    (4097, 0, 2),
    (32703, 64, 2),    # padded observable bit 32767 fits exactly
    (32703, 65, 0),    # padded observable bit 32768 does not
    (32768, 0, 2),
    (32769, 0, 0),
])
def test_last_place_and_padded_observable(width, obs, words):
    _lookup(_exercise(_plan(width, obs=obs)), 129, words)


@pytest.mark.parametrize("channel,extra,words", [
    ("f", False, 1), ("p", False, 1), ("d", False, 1),
    ("first", False, 1), ("both", False, 2), ("cancel", False, 2),
    ("2", True, 0), ("both", True, 0),
])
def test_pairs_masks_overlap_and_three_place_fallback(channel, extra, words):
    plan = _plan(4103, obs=3, channel=channel, extra=extra)
    _lookup(_exercise(plan, cancel=channel == "cancel"), 129, words)


def test_block_offsets_and_unequal_rates():
    plan = _plan(4103, obs=3, split=True, sites=17408)     # a block has at most 16,384 sites
    _lookup(_exercise(plan), 17408, 2)


@pytest.mark.parametrize("sites,words", [(131071, 2), (131072, 0)])
def test_pair_lookup_budget_includes_the_group(sites, words):
    plan = _plan(4097, sites=sites, rate=0.002)
    delta = _exercise(plan)
    _lookup(delta, sites, words)
    if plan.native is not None and words and np.dtype(np.intp).itemsize == 8:
        assert delta == LIMIT


def test_shared_first_pair_build():
    plan = _plan(4103, obs=1, channel="both")
    before = _retained(plan)
    seeds = [72, 921, 8123]
    expected = [_draw(plan, False, seed=s) for s in seeds]
    ready = Barrier(len(seeds))
    with ThreadPoolExecutor(len(seeds)) as pool:
        futures = [pool.submit(_draw, plan, True, seed=s, barrier=ready) for s in seeds]
        for want, future in zip(expected, futures, strict=True):
            _same(want, future.result())
    _lookup(_retained(plan)-before, 129, 2)


def test_shifted_column_draw_skips_the_row_lookup_before_and_after_publication():
    # Identity relations let RecordRows consume the same detections as bit
    # columns. Its True return is proof the column path was actually used.
    width = 4103
    plan = _plan(width)
    if plan.native is not None:
        records = _backend._native().RecordRows(
            2, width, 1, np.arange(width+1, dtype=np.int64), np.arange(width, dtype=np.int64),
            np.ones(width, np.int64), np.zeros(width, np.int64))
    before = _retained(plan)
    for warm in (False, True):
        if warm:
            _same(_draw(plan, False), _draw(plan, True))
            _lookup(_retained(plan)-before, 129, 2)
        held = _retained(plan)
        first, n = (1024, 1031) if warm else (0, MINIMUM)
        seed = 44 + int(warm)
        key = ForwardShots(plan, seed, first+n).key
        expected = _draw(plan, False, first=first, n=n, seed=seed)[0]
        if plan.native is None:
            # Identity relations keep the rows themselves. Start within
            # the stream, and pack from dense to test the final partial byte.
            dense = _draw(plan, True, first=first, n=n, seed=seed, packed=False)[0]
            out = np.packbits(dense, axis=1, bitorder="little")
        else:
            out = np.full_like(expected, 0xA5)
            assert records.sample(*key, first, n, None, out, True, _backend.native_isa(), False, plan.native, True)
        assert np.array_equal(out, expected) and out.any()
        assert _retained(plan) == held
