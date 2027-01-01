"""Independent controls for XOR of live plain xDEM hits into dense rows."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

from . import _xdem_text


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_stock_xor_xdem_dense"), reason="native dense XOR unavailable")


def _v(*values):
    return np.array(values, dtype=np.int64)


def _inputs():
    return [_v(0, 1, 2, 2, 3), _v(0, 2, 2, 5), _v(0, 2, 2, 6), _v(2, 5, 1, 2, 1, 7)]


@pytest.mark.parametrize("width", [8, 9, 31, 32, 33, 64, 255, 256, 257, 4097])
def test_live_dense_xor_exact_and_reversible(width):
    hits, first, ptr, idx = arrays = _inputs()
    idx[-1] = width - 1
    for a in arrays:
        a.flags.writeable = False
    data = np.full(width * 4 + 19, 0xa5, np.uint8)
    dst = data[3:-16].reshape(4, width)
    expected = dst.copy()
    for i in range(len(first) - 1):
        shots = hits[first[i]:first[i+1]]
        cols = idx[ptr[i]:ptr[i+1]]
        np.bitwise_xor.at(expected, np.ix_(shots, cols), 1)
    assert mx._live_dense_xor(dst, *arrays)
    np.testing.assert_array_equal(dst, expected)
    assert NATIVE._xor_xdem_dense(dst, *arrays)
    assert (data == 0xa5).all()


@pytest.mark.parametrize("field", [0, 3])
def test_empty_columns_still_require_aligned_addresses(field):
    # NumPy reports even misaligned empty arrays as aligned.
    buf = np.empty(16, np.uint8)
    bad = np.ndarray((0,), dtype=np.int64, buffer=buf, offset=1)
    assert bad.ctypes.data % np.dtype(np.int64).alignment
    args = [_v(), _v(0, 0), _v(0, 0), _v()]
    args[field] = bad
    dst = np.full((2, 3), 0x5a, np.uint8)
    assert not NATIVE._xor_xdem_dense(dst, *args)
    assert not mx._live_dense_xor(dst, *args)
    assert (dst == 0x5a).all()


def test_zero_width_and_empty_lines():
    for n, w in [(0, 0), (5, 0), (0, 9)]:
        dst = np.empty((n, w), dtype=np.uint8)
        assert NATIVE._xor_xdem_dense(dst, _v(), _v(0), _v(0), _v())
    dst = np.empty((5, 0), dtype=np.uint8)
    assert NATIVE._xor_xdem_dense(dst, _v(1), _v(0, 1), _v(0, 0), _v())
    assert not NATIVE._xor_xdem_dense(dst, _v(1), _v(0, 1), _v(0, 1), _v(0))


@pytest.mark.parametrize("field,values", [
    (0, [0, 1, 2, 3, -1]), (0, [0, 1, 2, 3, 4]), (0, [0, 1, 2, 3, 2**63-1]),
    (1, []), (1, [0, 2, 5]), (1, [1, 2, 2, 5]), (1, [0, -1, 2, 5]),
    (1, [0, 3, 2, 5]), (1, [0, 2, 2, 4]), (1, [0, 2, 2, 6]),
    (2, []), (2, [0, 2, 6]), (2, [1, 2, 2, 6]), (2, [0, 4, 2, 6]),
    (2, [0, 2, 2, 5]), (2, [0, 2, 2, 7]), (2, [0, -1, 0, 6]),
    (3, [2, 5, 1, 2, 1, -1]), (3, [2, 5, 1, 2, 1, 8]), (3, [2, 5, 1, 2, 1, 2**63-1]),
])
def test_bad_late_input_declines_before_early_writes(field, values):
    arrays = _inputs()
    arrays[field] = _v(*values)
    dst = np.full((4, 8), 0x5a, np.uint8)
    assert not NATIVE._xor_xdem_dense(dst, *arrays)
    assert (dst == 0x5a).all()


@pytest.mark.parametrize("field", range(4))
@pytest.mark.parametrize("delta", [-24, 0, 24])
def test_overlap_with_any_input_fails_before_writes(field, delta):
    arena = np.full(128, 0x5a, np.uint8)
    arrays = _inputs()
    original = arrays[field]
    a = arena[48+delta:48+delta+original.nbytes].view(np.int64)
    a[:] = original
    arrays[field] = a
    dst = arena[48:80].reshape(4, 8)
    before = arena.copy()
    assert not NATIVE._xor_xdem_dense(dst, *arrays)
    np.testing.assert_array_equal(before, arena)


@pytest.mark.parametrize("field", range(4))
def test_refuses_unaligned_strided_byteswapped_and_subclasses(field):
    class Odd(np.ndarray):
        pass

    arrays = _inputs()
    a = arrays[field]
    unaligned = np.empty(a.nbytes + 1, np.uint8)[1:].view(np.int64)
    unaligned[:] = a
    dst = np.full((4, 8), 0x5a, np.uint8)
    for other in (unaligned, a[::-1], a.astype(a.dtype.newbyteorder("S")), a.view(Odd), a.reshape(1, -1)):
        arrays[field] = other
        assert not mx._live_dense_xor(dst, *arrays)
    arrays[field] = a
    for other in (dst[:, ::2], dst.view(Odd), dst.astype(np.int8), dst.ravel()):
        assert not mx._live_dense_xor(other, *arrays)
    dst.flags.writeable = False
    assert not mx._live_dense_xor(dst, *arrays)
    assert (dst == 0x5a).all()


def test_sparse_live_target_preflight_only_reads_fired_indices():
    # A wide inactive row contributes no targets to the dense writer.
    # Turning the same row on must decline before applying any earlier XOR.
    idx = np.full(131075, -1, np.int64)
    idx[0], idx[-1] = 5, 7
    ptr = _v(0, 1, len(idx)-1, len(idx))
    data = np.zeros((3, 8), np.uint8)
    assert NATIVE._xor_xdem_dense(data, _v(1, 2), _v(0, 1, 1, 2), ptr, idx)
    assert int(data.sum()) == 2 and data[1, 5] == 1 and data[2, 7] == 1
    before = data.copy()
    assert not NATIVE._xor_xdem_dense(data, _v(1, 0, 2), _v(0, 1, 2, 3), ptr, idx)
    np.testing.assert_array_equal(before, data)
    # Every offset still needs to be valid, even with no active lines.
    ptr[2] = 0
    assert not NATIVE._xor_xdem_dense(data, _v(), _v(0, 0, 0, 0), ptr, idx)
    np.testing.assert_array_equal(before, data)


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


@pytest.mark.parametrize("nd,no,n", [(2, 2, 4097), (30, 2, 4097), (64, 7, 8192),
                                    (255, 2, 4096), (257, 9, 4097), (32, 2, 65536)])
@pytest.mark.parametrize("lean", [False, True])
def test_public_live_activation_width_rng_views_and_postselect(monkeypatch, nd, no, n, lean):
    model = _xdem_text.read(_text(nd, no), sampler_only=lean)
    used = []
    writer = mx._live_dense_xor

    def track(*args):
        used.append(writer(*args))
        return used[-1]

    monkeypatch.setattr(mx, "_live_dense_xor", track)
    seed = 2**64 - 1
    expected = _oracle(seed, n, nd, no)
    det, obs = model.sample(n, seed=seed, threads=1)
    assert used == [True]
    assert type(det) is np.ndarray and type(obs) is np.ndarray
    assert det.base is obs.base and det.base.shape == (n, nd + no) and det.base.flags.owndata
    assert not np.shares_memory(det, obs) and det.flags.writeable and obs.flags.writeable
    for actual, ref in zip((det, obs), expected, strict=True):
        assert actual.dtype == ref.dtype and actual.strides == ref.strides
        np.testing.assert_array_equal(actual, ref)
    det.fill(0xa5)
    selected = model.sample(n, seed=seed, postselect=[0], threads=2)
    keep = expected[0][:, 0] == 0
    assert used == [True, True]
    assert selected[2] == dict(attempts=n, passed=int(keep.sum()), discarded=int((~keep).sum()))
    for actual, ref in zip(selected[:2], expected, strict=True):
        np.testing.assert_array_equal(actual, ref[keep])
    if lean:
        packed = model.sample(n, seed=seed, bit_packed=True)
        assert used == [True, True]
        for actual, ref in zip(packed, expected, strict=True):
            np.testing.assert_array_equal(actual, np.packbits(ref, axis=1, bitorder="little"))
    assert (det == 0xa5).all()


def test_dispatch_fallback_and_live_edits(monkeypatch):
    from sdim import _magic_xdem_kernel as kernel

    model = mx.read_xdem("error(1) D0\nerror(0) D2\n")
    view = model._line_view()
    n = 4097
    assert model.sample(n, seed=2)[0][:, 0].all()
    view._idx[0] = 2
    dst = model.sample(n, seed=2)[0]
    assert dst[:, 2].all() and not dst[:, :2].any()

    def sentinel(*args):
        raise RuntimeError("plain replacement reached")

    with monkeypatch.context() as patch:
        patch.setattr(kernel, "xor_plain_ranges", sentinel)
        with pytest.raises(RuntimeError, match="plain replacement reached"):
            model.sample(n, seed=2)
    raw = np.full((4, 8), 0x5a, np.uint8)
    for obj, name in [(NATIVE, "_xor_xdem_dense"), (NATIVE, "_stock_xor_xdem_dense"),
                      (mx, "_native"), (_backend, "_native"), (np, "zeros")]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, name, sentinel)
            assert not mx._live_dense_xor(raw, *_inputs())
    with _backend._without_native():
        assert not mx._live_dense_xor(raw, *_inputs())
    assert (raw == 0x5a).all()


def test_live_dispatch_reads_current_modules_and_bindings(monkeypatch):
    import sys
    from sdim import _lazy_jit, _magic_xdem_kernel as kernel

    assert mx._stock_plain_xor()
    for module in (kernel, _lazy_jit):
        for substitute in (None, object()):
            with monkeypatch.context() as patch:
                patch.setitem(sys.modules, module.__name__, substitute)
                assert not mx._stock_plain_xor()
    for module, key in ((kernel, "xor_plain_ranges"), (kernel, "_ORIGINAL_XOR"), (_lazy_jit, "_Kernel")):
        with monkeypatch.context() as patch:
            patch.delattr(module, key)
            assert not mx._stock_plain_xor()
    with monkeypatch.context() as patch:
        patch.delitem(sys.modules, kernel.__name__)
        assert mx._stock_plain_xor()
    assert mx._stock_plain_xor()


def test_concurrent_replays_keep_rows_private():
    model = _xdem_text.read(_text(31, 2), sampler_only=True)
    seeds = (17, 28, 39, 17, 42, 39)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(lambda s: model.sample(4097, seed=s), seeds))
    assert len({id(d.base) for d, o in rows}) == len(seeds)
    for seed, pair in zip(seeds, rows, strict=True):
        for actual, ref in zip(pair, _oracle(seed, 4097, 31, 2), strict=True):
            np.testing.assert_array_equal(actual, ref)
