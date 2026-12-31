"""Dense short samples keep the views, replacement hooks and stream of the ordinary call."""
from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import weakref

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


NATIVE = _backend._native()
ROOT = Path(__file__).parent / "testdata" / "xtim" / "xdem"
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_stock_xdem_same_bindings")
                                or not hasattr(NATIVE, "_stock_xdem_draw_dense"),
                                reason="needs the dense native reader and binding validation")


def _attempt(m, n=32, seed=765):
    return mx._dense_rows(m, n, seed, m.num_detectors, m.num_observables)


def _layout(a):
    return (type(a), a.dtype, a.shape, a.strides, a.flags.c_contiguous, a.flags.f_contiguous,
            a.flags.owndata, a.flags.writeable, a.flags.aligned)


def _equal(actual, expected):
    assert len(actual) == len(expected) == 2
    for pair in (actual, expected):
        assert pair[0].base is pair[1].base and type(pair[0].base) is np.ndarray
        assert not np.shares_memory(*pair)
    for a, b in zip(actual, expected, strict=True):
        assert _layout(a) == _layout(b) and _layout(a.base) == _layout(b.base)
        assert type(a.base.base) is type(b.base.base)
        np.testing.assert_array_equal(a, b)


def _reference(model, n, seed, threads, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(mx, "_dense_rows", lambda *args: None)
        return model.sample(n, seed=seed, threads=threads)


@pytest.mark.parametrize("name", ["ccz_toy_obs", "cultivation_d5", "cultivation_d3_rate", "distillation_15_1_3"])
@pytest.mark.parametrize("lean", [False, True])
def test_dense_activation_and_previous_views(monkeypatch, name, lean):
    path = ROOT / (name + ".xdem")
    old, new = (mx.XdemModel.from_file(path, sampler_only=lean) for _ in range(2))
    for n, seed in ((2, 765), (32, 0), (257, 2**64-1), (1024, 19), (1025, 19), (4096, 31), (32, 765)):
        for threads in (None, 1):
            expected = _reference(old, n, seed, threads, monkeypatch)
            actual = new.sample(n, seed=seed, threads=threads)
            _equal(actual, expected)
            raw = _attempt(new, n, seed)
            assert raw is not None
            _equal((raw[:, :new.num_detectors], raw[:, new.num_detectors:]), expected)
            packed = new.sample(n, seed=seed, threads=threads, bit_packed=True)
            for a, b in zip(actual, packed, strict=True):
                np.testing.assert_array_equal(np.packbits(a, axis=1, bitorder="little"), b)
            actual[0].fill(0xa5)
            np.testing.assert_array_equal(actual[1], expected[1])
            _equal(new.sample(n, seed=seed, threads=threads), expected)
            assert (actual[0] == 0xa5).all()
    with _backend._without_pool():
        _equal(new.sample(1024, seed=31), _reference(old, 1024, 31, None, monkeypatch))


def test_public_dense_hits_reader_and_keeps_packed_route(monkeypatch):
    model = mx.XdemModel.from_file(ROOT / "ccz_toy_obs.xdem", sampler_only=True)
    original = mx._dense_rows
    observed = []

    def reader(*args):
        matrix = original(*args)
        observed.append((args[1], args[2], matrix is not None))
        return matrix

    monkeypatch.setattr(mx, "_dense_rows", reader)
    for seed in (1, 765):
        model.sample(32, seed=seed)
        model.sample(32, seed=seed, bit_packed=True)
    assert observed == [(32, 1, True), (32, 765, True)]


@pytest.mark.parametrize("text", [
    "error(0.01) L8\n", "error(1) D254 L0\n", "error(1) D7\n",
    "error(0.625) D2 D63 L1\nerror(0.25) D2 L20\n",
])
def test_plain_zero_widths_and_last_columns(monkeypatch, text):
    old, new = mx.read_xdem(text), mx.read_xdem(text)
    assert _attempt(new) is not None
    for n in (31, 1024):
        _equal(new.sample(n, seed=91), _reference(old, n, 91, None, monkeypatch))


def test_plain_target_edit_not_hidden_by_cached_packed_plan():
    model = mx.read_xdem("error(1) D0\nerror(0) D2\n")
    model.sample(32, seed=5, bit_packed=True)
    view = model._line_view()
    view._idx[0] = 1
    rows = model.sample(32, seed=5)[0]
    assert (rows[:, 1] == 1).all() and not rows[:, [0, 2]].any()
    view._p[0] = 0.
    assert not model.sample(32, seed=5)[0].any()


@pytest.mark.parametrize("owner,field", [
    ("np", "zeros"), ("np", "empty"), ("np", "uint8"), ("np", "cumsum"),
    ("np", "multiply"), ("np", "arange"), ("np", "asarray"), ("np", "array"),
    ("backend", "_native"), ("backend", "_pool_module"), ("native", "output_array"),
    ("rng", "default_rng"), ("rng", "SeedSequence"), ("module", "output_empty"),
    ("module", "_native_redraw"), ("module", "_packed_plan"), ("module", "_fired"),
    ("module", "native_isa"), ("class", "_native_shots"), ("class", "_arrays"),
    ("class", "_line_view"), ("class", "_selected"), ("class", "_as_read"),
    ("native", "xdem_repeats"), ("native", "xdem_redraw"), ("native", "_xdem_short_plan"),
    ("native", "_stock_xdem_draw_dense"), ("native", "_stock_xdem_draw"),
])
def test_warmed_route_declines_replacements(monkeypatch, owner, field):
    m = mx.XdemModel.from_file(ROOT / "ccz_toy_obs.xdem", sampler_only=True)
    assert _attempt(m) is not None
    target = {"backend": _backend, "module": mx, "np": np, "rng": np.random, "class": mx.XdemModel, "native": NATIVE}[owner]

    class Trap:
        def __eq__(self, other):
            raise AssertionError("compared replacement")

        def __get__(self, obj, cls):
            raise AssertionError("resolved descriptor")

    with monkeypatch.context() as patch:
        patch.setattr(target, field, Trap())
        assert _attempt(m) is None
    assert _attempt(m) is not None


def test_replaced_size_and_thread_hooks_do_not_observe_extra_comparisons(monkeypatch):
    model = mx.XdemModel.from_file(ROOT / "ccz_toy_obs.xdem", sampler_only=True)

    class Trap:
        def __eq__(self, other):
            raise AssertionError("compared thread replacement")

        def __lt__(self, other):
            raise AssertionError("ordered size replacement")

    item = Trap()
    assert mx._dense_rows(model, 32, 765, item, item) is None
    monkeypatch.setattr(mx, "_check_threads", lambda threads: item)
    marker = object()
    monkeypatch.setattr(model, "_native_shots", lambda *args: (args[5], marker))
    threads, result = model.sample(32, seed=765)
    assert threads is item and result is marker


def test_custom_draw_output_and_seed_hooks_are_called(monkeypatch):
    m = mx.XdemModel.from_file(ROOT / "ccz_toy_obs.xdem", sampler_only=True)
    expected = m.sample(32, seed=765)
    for owner, attr in [(mx, "_fired"), (mx, "output_empty"), (np.random, "default_rng")]:
        original = getattr(owner, attr)
        calls = []

        def traced(*args, **kwargs):
            calls.append(True)
            return original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(owner, attr, traced)
            actual = m.sample(32, seed=765)
        assert calls
        _equal(actual, expected)
    with _backend._without_native():
        assert _attempt(m) is None


def test_custom_plain_kernel_still_sees_dense_draw(monkeypatch):
    from sdim import _magic_xdem_kernel as kernel
    model = mx.read_xdem("error(1) D0\n")
    assert _attempt(model) is not None

    # A cold wrapper and its resolved dispatcher are both stock. A
    # deleted or replaced dispatcher must still take the ordinary route.
    with monkeypatch.context() as patch:
        patch.setattr(kernel, "xor_plain_ranges", kernel._ORIGINAL_XOR)
        assert _attempt(model) is not None
    dispatcher = kernel._ORIGINAL_XOR.resolve()
    assert kernel.xor_plain_ranges is dispatcher
    assert _attempt(model) is not None
    with monkeypatch.context() as patch:
        patch.setattr(kernel, "xor_plain_ranges", None)
        assert _attempt(model) is None
        patch.delattr(kernel, "xor_plain_ranges")
        assert _attempt(model) is None

    def sentinel(*args):
        raise RuntimeError("custom dense writer")

    monkeypatch.setattr(kernel, "xor_plain_ranges", sentinel)
    with pytest.raises(RuntimeError, match="custom dense writer"):
        model.sample(32, seed=71)


def test_edited_lines_and_axes_fall_back():
    m = mx.XdemModel.from_file(ROOT / "ccz_toy_obs.xdem", sampler_only=False)
    assert _attempt(m) is not None
    m.lines[0].p = .75
    assert _attempt(m) is None
    m = mx.XdemModel.from_file(ROOT / "ccz_toy_obs.xdem", sampler_only=True)
    assert _attempt(m) is not None
    m.axes[0].sign ^= 1
    assert _attempt(m) is None


def test_decline_wrong_options_and_use_postselection(monkeypatch):
    m = mx.XdemModel.from_file(ROOT / "ccz_toy_obs.xdem", sampler_only=True)

    def unexpected(*args):
        raise AssertionError("unexpected dense shortcut")

    monkeypatch.setattr(mx, "_dense_rows", unexpected)
    for n in (0, 1, 4097):
        assert len(m.sample(n, seed=5)[0]) == n
    for opts in (dict(seed=None), dict(seed=np.random.SeedSequence(5)), dict(seed=2**64),
                 dict(seed=5, bit_packed=True), dict(seed=5, threads=2)):
        assert len(m.sample(32, **opts)[0]) == 32
    dets, obs, stats = m.sample(32, seed=5, postselect=[0])
    assert len(dets) == len(obs) == stats["passed"] and stats["attempts"] == 32 and not dets[:, 0].any()
    with pytest.raises(ValueError):
        m.sample(32, seed=5, threads=0)
    with pytest.raises(ValueError):
        m.sample(32, seed=-1)


def test_refuse_invalid_direct_geometry_or_alias_without_writes():
    m = mx.read_xdem("error(0.125) D0 D1\n")
    plan, flat = mx._packed_plan(m)
    p = flat[0].copy()
    for n in (0, 1, 4097):
        dst = np.full((n, 2), 0xa5, np.uint8)
        assert not plan._draw_dense(4, p, dst, "scalar") and (dst == 0xa5).all()
    original = p.copy()
    with pytest.raises(ValueError, match="overlaps"):
        plan._draw_dense(4, p, p.view(np.uint8).reshape(4, 2), "scalar")
    np.testing.assert_array_equal(p, original)
    dst = np.full((47, 2), 0xa5, np.uint8)
    for column, rows in ((p, dst[:, :1].copy()), (np.zeros(2), dst)):
        with pytest.raises(ValueError, match="dense sizes"):
            plan._draw_dense(4, column, rows, "scalar")
        assert (rows == 0xa5).all()
    for q in (np.nan, -1., 1.001):
        p[0] = q
        assert not plan._draw_dense(4, p, dst, "scalar") and (dst == 0xa5).all()
    for malformed in (dst[:, ::-1], dst.astype(np.int16)):
        with pytest.raises(TypeError):
            plan._draw_dense(4, original, malformed, "scalar")
    dst.flags.writeable = False
    with pytest.raises(TypeError):
        plan._draw_dense(4, original, dst, "scalar")


def test_concurrent_rows_do_not_retain_or_alias(monkeypatch):
    model = mx.XdemModel.from_file(ROOT / "cultivation_d5.xdem", sampler_only=True)
    expected = [_reference(model, 1024, i, 1, monkeypatch) for i in range(4)]
    with ThreadPoolExecutor(4) as pool:
        actual = list(pool.map(lambda i: model.sample(1024, seed=i, threads=1), range(4)))
    for i in range(4):
        _equal(actual[i], expected[i])
    refs = [weakref.ref(row[0].base) for row in actual]
    del actual
    gc.collect()
    assert not any(ref() is not None for ref in refs)
