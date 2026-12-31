"""Independent controls for XOR of live plain xDEM hits into split packed rows."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

from . import _xdem_text


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_stock_xor_xdem_full"), reason="native full-view XOR unavailable")


def _v(*values):
    return np.array(values, dtype=np.int64)


def _inputs():
    return [_v(0, 1, 2, 2, 3), _v(0, 2, 2, 5), _v(0, 2, 2, 6), _v(2, 5, 1, 2, 1, 7)]


@pytest.mark.parametrize("nd,no", [
    (0, 1), (1, 0), (7, 7), (7, 8), (8, 1), (9, 17), (15, 16),
    (16, 15), (31, 1), (32, 2), (33, 65), (64, 0), (65, 64), (257, 9),
])
def test_split_padding_collision_and_reversal(nd, no):
    hits, first, ptr, idx = arrays = _inputs()
    width = nd + no
    idx[:] = [0, width-1, 0, width-1, 0, width//2]
    for a in arrays:
        a.flags.writeable = False
    expected = np.zeros((4, width), np.uint8)
    for i in range(len(first) - 1):
        shots = hits[first[i]:first[i+1]]
        cols = idx[ptr[i]:ptr[i+1]]
        np.bitwise_xor.at(expected, np.ix_(shots, cols), 1)
    parts = [np.packbits(part, axis=1, bitorder="little") for part in (expected[:, :nd], expected[:, nd:])]
    dst = [np.full(a.shape, 0xa5, np.uint8) for a in parts]
    assert NATIVE._xor_xdem_full(*dst, nd, no, *arrays)
    for actual, ref in zip(dst, parts, strict=True):
        np.testing.assert_array_equal(actual, ref ^ 0xa5)
    assert NATIVE._xor_xdem_full(*dst, nd, no, *arrays)
    assert all((a == 0xa5).all() for a in dst)


def test_empty_and_inactive_targets():
    for n, nd, no in [(0, 0, 0), (5, 0, 0), (0, 9, 5), (0, 0, 8)]:
        d, o = [np.empty((n, (k+7)//8), np.uint8) for k in (nd, no)]
        assert NATIVE._xor_xdem_full(d, o, nd, no, _v(), _v(0), _v(0), _v())
    d, o = np.empty((5, 0), np.uint8), np.empty((5, 0), np.uint8)
    assert NATIVE._xor_xdem_full(d, o, 0, 0, _v(1), _v(0, 1, 1), _v(0, 0, 1), _v(-1))
    assert not NATIVE._xor_xdem_full(d, o, 0, 0, _v(1), _v(0, 0, 1), _v(0, 0, 1), _v(-1))
    misaligned = np.empty(9, np.uint8)[1:].view(np.int64)[:0]
    assert not NATIVE._xor_xdem_full(d, o, 0, 0, misaligned, _v(0), _v(0), _v())


@pytest.mark.parametrize("field,values", [
    (0, [0, 1, 2, 3, -1]), (0, [0, 1, 2, 3, 4]), (0, [0, 1, 2, 3, 2**63-1]),
    (1, []), (1, [0, 2, 5]), (1, [1, 2, 2, 5]), (1, [0, 3, 2, 5]), (1, [0, 2, 2, 4]),
    (2, []), (2, [0, 2, 6]), (2, [0, 4, 2, 6]), (2, [0, 2, 2, 5]), (2, [0, 2, 2, 7]),
    (3, [2, 5, 1, 2, 1, -1]), (3, [2, 5, 1, 2, 1, 8]), (3, [2, 5, 1, 2, 1, 2**63-1]),
])
def test_declines_before_writes_including_padding(field, values):
    arrays = _inputs()
    arrays[field] = _v(*values)
    dst = [np.full((4, 1), 0x5a, np.uint8) for _ in range(2)]
    assert not NATIVE._xor_xdem_full(*dst, 5, 3, *arrays)
    assert all((a == 0x5a).all() for a in dst)


@pytest.mark.parametrize("target", [0, 1])
def test_invalid_shapes_and_partial_overlap(target):
    d = np.full((4, 1), 0x5a, np.uint8)
    for bad in (np.empty((4, 2), np.uint8), np.empty((3, 1), np.uint8)):
        dst = [d, d]
        dst[target] = bad
        assert not NATIVE._xor_xdem_full(*dst, 5, 3, *_inputs())
    for field in range(4):
        arrays = _inputs()
        other = arrays[field].view(np.uint8)[-4:].reshape(4, 1)
        saved = other.copy()
        dst = [d, d]
        dst[target] = other
        assert not NATIVE._xor_xdem_full(*dst, 5, 3, *arrays)
        np.testing.assert_array_equal(saved, other)
    for delta in (0, 1, 3):
        arena = np.full(8, 0x5a, np.uint8)
        dst = [arena[i:i+4].reshape(4, 1) for i in (0, delta)]
        assert not NATIVE._xor_xdem_full(*dst[::1-2*target], 5, 3, *_inputs())
        assert (arena == 0x5a).all()
    assert (d == 0x5a).all()


def _oracle(seed, n, nd, no):
    # Generate all first choices before any without-replacement redraw.
    seq = np.random.SeedSequence(seed, spawn_key=(0,))
    rng = np.random.default_rng(seq)
    rates = np.array([.125, .999, .001, 1.])
    counts = rng.binomial(n, rates)
    hits = rng.integers(0, n, size=int(counts.sum()), dtype=np.int64)
    out = np.zeros((n, nd + no), np.uint8)
    start = 0
    for targets, count in zip(([0, nd], [nd-1], [0, nd-1], [nd+no-1]), counts.tolist(), strict=True):
        used = hits[start:start+count]
        if len(set(used)) < count:
            used = rng.choice(n, size=count, replace=False)
        for col in targets:
            out[used, col] ^= 1
        start += count
    return out[:, :nd], out[:, nd:]


def _text(nd, no):
    return (f"xdem 1 detectors {nd} observables {no} gauge 0 hidden 0 tc 4\n"
            f"error(0.125) D0 L0\nerror(0.999) D{nd-1}\n"
            f"error(0.001) D0 D{nd-1}\nerror(1) L{no-1}\n")


@pytest.mark.parametrize("nd,no,n", [(2, 2, 1025), (8, 8, 4096), (9, 2, 4097),
                                    (31, 1, 16384), (257, 9, 4097), (32, 2, 65536)])
@pytest.mark.parametrize("layout", ["dem", "dem_hint", "xdem", "xdem_hint"])
def test_public_packed_reader_and_postselection(monkeypatch, nd, no, n, layout):
    text = _text(nd, no)
    if layout.startswith("dem"):
        text = text.partition("\n")[2]
    model = _xdem_text.read(text, sampler_only=layout.endswith("_hint"))
    used = []
    writer = mx._live_packed_xor

    def track(*args):
        used.append(writer(*args))
        return used[-1]

    monkeypatch.setattr(mx, "_live_packed_xor", track)
    seed = 2**64 - 1
    dense = _oracle(seed, n, nd, no)
    expected = [np.packbits(a, axis=1, bitorder="little") for a in dense]
    det, obs = model.sample(n, seed=seed, threads=1, bit_packed=True)
    activations = [] if layout == "xdem_hint" else [True]
    assert used == activations
    assert not np.shares_memory(det, obs)
    for actual, ref in zip((det, obs), expected, strict=True):
        assert type(actual) is np.ndarray and actual.dtype == ref.dtype
        assert actual.flags.owndata and actual.flags.writeable and actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, ref)
    det.fill(0xa5)
    selected = model.sample(n, seed=seed, postselect=[0], threads=2, bit_packed=True)
    keep = dense[0][:, 0] == 0
    assert used == 2 * activations
    assert selected[2] == dict(attempts=n, passed=int(keep.sum()), discarded=int((~keep).sum()))
    for actual, ref in zip(selected[:2], expected, strict=True):
        np.testing.assert_array_equal(actual, ref[keep])
    assert (det == 0xa5).all()


def test_dispatch_fallback_live_edits_and_materialization(monkeypatch):
    from sdim import _magic_xdem_kernel as kernel

    model = _xdem_text.read("error(1) D0\nerror(0) D2\n")
    view = model._line_view()
    n = 4097
    assert (model.sample(n, seed=2, bit_packed=True)[0] == 1).all()
    view._idx[0] = 2
    assert (model.sample(n, seed=2, bit_packed=True)[0] == 4).all()

    def sentinel(*args):
        raise RuntimeError("plain replacement reached")

    with monkeypatch.context() as patch:
        patch.setattr(kernel, "xor_plain_ranges", sentinel)
        with pytest.raises(RuntimeError, match="plain replacement reached"):
            model.sample(n, seed=2, bit_packed=True)
    d, o = np.zeros((4, 1), np.uint8), np.zeros((4, 0), np.uint8)
    args = (model, d, o, 3, 0, _v(0), _v(0, 1, 1), view._ptr, view._idx)
    assert mx._live_packed_xor(*args)
    assert d[0, 0] == 4
    d.fill(0)
    for obj, name in [(NATIVE, "_xor_xdem_full"), (NATIVE, "_stock_xor_xdem_full"),
                      (NATIVE, "xor_xdem_ranges"), (NATIVE, "_stock_xor_xdem_ranges"),
                      (mx, "_native"), (_backend, "_native"), (np, "zeros")]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, name, sentinel)
            assert not mx._live_packed_xor(*args)
    with _backend._without_native():
        assert not mx._live_packed_xor(*args)
    assert not mx._live_packed_xor(*args[:-1], view._idx.copy())
    o.flags.writeable = False
    assert not mx._live_packed_xor(*args)
    o.flags.writeable = True
    assert type(model.lines) is list
    assert not mx._live_packed_xor(*args)
    assert not d.any()
    assert (model.sample(n, seed=2, bit_packed=True)[0] == 4).all()


def test_concurrent_split_draws_private():
    model = _xdem_text.read(_text(31, 2))
    seeds = (17, 28, 39, 17, 42, 39)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(lambda s: model.sample(4097, seed=s, bit_packed=True), seeds))
    assert len({id(out) for pair in rows for out in pair}) == 2*len(seeds)
    for seed, pair in zip(seeds, rows, strict=True):
        for actual, ref in zip(pair, _oracle(seed, 4097, 31, 2), strict=True):
            np.testing.assert_array_equal(actual, np.packbits(ref, axis=1, bitorder="little"))


def test_logical_width_guard_preserves_legacy_physical_width():
    d = np.zeros((2, 1), np.uint8)
    o = np.zeros((2, 1), np.uint8)
    arrays = _v(0), _v(0, 1), _v(0, 1), _v(8)
    # The same observable byte has three, four or eight usable bits.
    assert not NATIVE._xor_xdem_full(d, o, 5, 3, *arrays)
    assert not d.any() and not o.any()
    assert NATIVE._xor_xdem_full(d, o, 5, 4, *arrays)
    assert o[0, 0] == 8 and not o[1, 0]
    NATIVE.xor_xdem_ranges(d, o, 5, *arrays)
    assert not d.any() and not o.any()
    arrays[-1][0] = 12
    assert not NATIVE._xor_xdem_full(d, o, 5, 7, *arrays)
    NATIVE.xor_xdem_ranges(d, o, 5, *arrays)
    assert o[0, 0] == 128 and not o[1, 0] and not d.any()
