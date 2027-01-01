"""Small sparse collision checks preserve both returned rows and the generator state."""
import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

from . import _xdem_text


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_stock_xdem_repeats"), reason="native range checks unavailable")


def _oracle(rng, shots, p):
    counts = rng.binomial(shots, p)
    first = np.zeros(len(counts)+1, np.int64)
    first[1:] = np.cumsum(counts)
    fs = rng.integers(0, shots, size=int(first[-1]), dtype=np.int64)
    collisions = []
    for i in np.flatnonzero(counts > 1):
        a, b = first[i:i+2]
        if len(set(fs[a:b])) != b - a:
            collisions.append(int(i))
            fs[a:b] = rng.choice(shots, size=b - a, replace=False)
    return fs, first, collisions


def _run(shots, p, seed):
    ours, control = np.random.default_rng(seed), np.random.default_rng(seed)
    if seed & 1:
        for rng in (ours, control):
            rng.integers(2**32, dtype=np.uint32)
    want, offsets, collisions = _oracle(control, shots, p)
    actual, first = mx._fired(ours, shots, p, ranges=True)
    np.testing.assert_array_equal(actual, want)
    np.testing.assert_array_equal(first, offsets)
    assert ours.bit_generator.state == control.bit_generator.state
    return len(want), collisions


@pytest.mark.parametrize("shots,lines", [(4096, 15), (4097, 15), (8192, 4095), (16384, 4096),
                                        (16385, 4096), (16384, 4097), (65536, 15), (100000, 15),
                                        (131072, 4096), (131073, 15), (131072, 4097)])
def test_sparse_collision_activation_and_bounds(monkeypatch, shots, lines):
    p = np.zeros(lines)
    p[[0, 5, -1]] = [.015, .001, .004]
    selected = []
    original = mx._small_repeats

    def seen(fs, first):
        check = original(fs, first)
        assert check is NATIVE.xdem_repeats
        selected.append(len(fs))
        return check

    monkeypatch.setattr(mx, "_small_repeats", seen)
    expected = []
    for seed in range(6):
        hits, _ = _run(shots, p, seed)
        if hits > 1 and not mx._index_by_shot(shots, hits):
            expected.append(hits)
    assert expected
    assert selected == (expected if shots <= 131072 and lines <= 4096 else [])


def test_many_redraws_include_late_lines_and_preserve_stream():
    p = np.zeros(97)
    p[[2, 14, 63, 96]] = [.007, .007, .007, .006]
    observed = []
    for seed in range(48):
        hits, repeated = _run(16384, p, seed)
        if not mx._index_by_shot(16384, hits):
            observed.extend(repeated)
    assert 96 in observed and len(set(observed)) > 1


@pytest.mark.parametrize("owner,name", [
    ("module", "_index_by_shot"), ("module", "_native"), ("module", "_native_redraw"),
    ("module", "_draws_as_choice"), ("backend", "_native"), ("np", "arange"), ("np", "repeat"),
    ("np", "multiply"), ("np", "int64"), ("np", "r_"), ("np", "cumsum"), ("np", "empty"),
    ("native", "xdem_repeats"), ("native", "_stock_xdem_repeats"), ("native", "xdem_redraw"),
])
def test_replaced_references_decline_without_invoking_them(monkeypatch, owner, name):
    hits = np.array([3, 1, 3], np.int64)
    first = np.array([0, 3], np.int64)
    obj = {"native": NATIVE, "module": mx, "backend": _backend, "np": np}[owner]
    assert mx._small_repeats(hits, first) is NATIVE.xdem_repeats

    def unexpected(*args, **kwargs):
        pytest.fail("changed helper was invoked during eligibility")

    with monkeypatch.context() as patch:
        patch.setattr(obj, name, unexpected)
        assert mx._small_repeats(hits, first) is None
    with _backend._without_native():
        assert mx._small_repeats(hits, first) is None


def test_existing_sort_hooks_are_still_visible(monkeypatch):
    calls = []
    repeat = np.repeat

    def watch(values, counts, *args, **kwargs):
        calls.append(len(values))
        return repeat(values, counts, *args, **kwargs)

    monkeypatch.setattr(np, "repeat", watch)
    got, _ = _run(4097, np.full(15, .001), 0)
    assert not mx._index_by_shot(4097, got) and calls == [15]


def test_nonstandard_inputs_decline():
    hits = np.array([1, 2, 3], np.int64)
    first = np.array([0, 1, 3], np.int64)
    unaligned = np.ndarray((3,), np.int64, buffer=np.empty(25, np.uint8), offset=1)
    for a in (hits.astype(np.uint64), hits[::-1], hits[:, None], unaligned):
        assert mx._small_repeats(a, first) is None
        assert mx._small_repeats(hits, a) is None


@pytest.mark.parametrize("packed", [False, True])
def test_requested_public_rows_equal_the_sort_path(monkeypatch, packed):
    text = ("xdem 1 detectors 9 observables 2 gauge 0 hidden 0 tc 3\n"
            "error(0.015) D0 D8\nerror(0.001) D3 L1\nerror(0.004) D1 D7 L0\n")
    model = _xdem_text.read(text, sampler_only=True)
    for shots in (4097, 8192, 16384, 65536, 100000, 131072):
        for seed in (7, 19, 2**64 - 1):
            args = dict(seed=seed, bit_packed=packed)
            with monkeypatch.context() as patch:
                patch.setattr(mx, "_small_repeats", lambda *_: None)
                expected = model.sample(shots, **args)
            actual = model.sample(shots, **args)
            for a, b in zip(actual, expected, strict=True):
                assert a.dtype == b.dtype and a.strides == b.strides
                np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", ["arange", "repeat", "multiply"])
def test_sort_hook_replaced_before_import_is_still_live(monkeypatch, name):
    import importlib.util
    import sys

    original = getattr(np, name)
    calls = []

    class Hook:
        def __getattr__(self, key):
            return getattr(original, key)

        def __call__(self, *args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)

    spec = importlib.util.spec_from_file_location("sdim._preimport_sort", mx.__file__)
    other = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, other)
    monkeypatch.setattr(np, name, Hook())
    spec.loader.exec_module(other)
    rng = np.random.default_rng(0)
    p = np.full(15, .001)
    calls.clear()
    hits, offsets = other._fired(rng, 4097, p, ranges=True)
    assert 1 < len(hits) < 4097 / 32 and len(offsets) == 16
    assert calls and other._small_repeats(hits, offsets) is None


@pytest.mark.parametrize("shots", [16385, 65536, 100000, 131072])
def test_large_mostly_empty_batches_still_sort(monkeypatch, shots):
    def unexpected(*args):
        pytest.fail("too few hits for a shot-indexed table")

    monkeypatch.setattr(mx, "_small_repeats", unexpected)
    for seed in range(5):
        n, _ = _run(shots, np.full(15, .00005), seed)
        assert 1 < n < shots / 128
