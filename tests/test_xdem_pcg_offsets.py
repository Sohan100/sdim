"""Warm compact xDEM draws from PCG64's public state and the guarded fallback."""

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

native = _backend._native()
_parts = np.__version__.split(".")
_version = tuple(map(int, _parts)) if len(_parts) == 3 and all(x.isdecimal() for x in _parts) else ()
_supported = (1, 23, 2) <= _version < (1, 27, 0) or (2, 0, 0) <= _version < (2, 6, 0)
needs_words = pytest.mark.skipif(native is None or not _supported or np.dtype(np.intp).itemsize < 8,
                                 reason="needs native 64-bit PCG64 counts and a supported NumPy")


def _rng(seed=43):
    key = np.random.SeedSequence(2**91 + seed, spawn_key=(7, 3))
    return np.random.Generator(np.random.PCG64(key))


def _words(rng):
    state = rng.bit_generator.state["state"]
    return tuple(part for x in (state["state"], state["inc"]) for part in (x % 2**64, x >> 64))


def _warm(p, shots=1024):
    view = p.view()
    view.flags.writeable = False
    table = mx._LineTable(view, np.zeros(len(p) + 1, np.int64), np.empty(0, np.int64), {})
    rng = _rng(11)
    table._rate_index = native.xdem_indexed_count_offsets(
        rng.bit_generator.capsule, rng.binomial, shots, view, np.empty(len(p) + 1, np.int64), None)
    assert table._rate_index is not None
    return table


def _compare(table, shots=1024, halves=0):
    a, b = _rng(), _rng()
    for rng in (a, b):
        for _ in range(halves):
            rng.integers(2**32, dtype=np.uint32)
        if halves == 2:
            # Make the stale word explicit even on versions that clear it.
            rng.bit_generator.state = dict(rng.bit_generator.state, has_uint32=0, uinteger=37)
    first = mx._try_count_offsets(a, shots, table._p, table)
    assert first is not None and first[0] == 0
    np.testing.assert_array_equal(np.diff(first), b.binomial(shots, table._p))
    assert a.bit_generator.state == b.bit_generator.state
    np.testing.assert_array_equal(a.integers(2**32, size=7, dtype=np.uint32),
                                  b.integers(2**32, size=7, dtype=np.uint32))


@needs_words
@pytest.mark.parametrize(("shots", "tail"), [(2, 0), (61, 1), (1024, 2), (12000, 3)])
def test_pcg_words_match_numpy(shots, tail):
    rates = np.linspace(.00001, min(.5, 29.99 / shots), 64)
    p = np.resize(rates, 65536 + tail)
    table = _warm(p, shots)
    out = np.empty(len(p) + 1, np.int64)
    rng = _rng()
    rng.bit_generator.advance(2**71 + 9)
    assert native._xdem_pcg_offsets(shots, p, out, table._rate_index, *_words(rng))
    assert out[0] == 0
    np.testing.assert_array_equal(np.diff(out), rng.binomial(shots, p))
    _compare(table, shots)


@needs_words
def test_pcg_revalidates_rates_and_mean_each_time():
    p = np.full(65536, .0003)
    p[-2:] = np.nextafter(30 / 1024, 0.), 30 / 1024
    table = _warm(p, 1023)
    index = table._rate_index
    args = table._p, np.empty(len(p) + 1, np.int64), index, *_words(_rng())
    assert native._xdem_pcg_offsets(1023, *args)
    assert not native._xdem_pcg_offsets(1024, *args)
    _compare(table)  # The old helper delegates one draw in file order.
    assert table._rate_index is index
    p[[0, -1]] = p[[-1, 0]]  # Retained writable alias, identical histogram.
    assert not native._xdem_pcg_offsets(1023, *args)
    _compare(table, 1023)
    assert table._rate_index is not index


@needs_words
def test_late_uncertain_pcg_draw_replays_from_the_start():
    p = np.full(65539, .0003)
    p[-1] = 1 - _rng().random(len(p))[-1] ** (1 / 1024)
    table = _warm(p)  # A different seed builds the index without hitting this boundary.
    a, b = _rng(), _rng()
    out = np.empty(len(p) + 1, np.int64)
    assert not native._xdem_pcg_offsets(1024, p, out, table._rate_index, *_words(a))
    assert mx._try_count_offsets(a, 1024, table._p, table) is None
    assert a.bit_generator.state == b.bit_generator.state
    got = mx._fired(a, 1024, table._p, ranges=True, _compact=True, _table=table)
    want = mx._fired(b, 1024, p, ranges=True)
    for x, y in zip(got, want, strict=True):
        np.testing.assert_array_equal(x, y)
    assert a.bit_generator.state == b.bit_generator.state


@needs_words
def test_pcg_rejects_bad_buffers_before_writing():
    n = 65536
    data = np.full(n + 2, .0003)
    index = _warm(data[:n])._rate_index
    words = _words(_rng())
    out = data.view(np.int64)
    odd = np.ndarray(n + 1, np.int64, buffer=bytearray(8 * (n + 1) + 1), offset=1)
    odd.view(np.float64)[:] = .0003
    dests = np.full(n + 2, -1, np.int64)
    for p, dest in ((data[:n], out[1:]), (data[1:-1], out[:-1]), (data[:n], odd),
                    (odd[:-1].view(np.float64), dests[:-1]), (data[:n], dests[:n]), (data[1:], dests)):
        assert not native._xdem_pcg_offsets(1024, p, dest, index, *words)
    np.testing.assert_array_equal(data, np.full_like(data, .0003))
    assert np.all(dests == -1) and np.all(odd.view(np.float64) == .0003)


@needs_words
@pytest.mark.parametrize("corrupt_probe", [False, True])
def test_pcg_dispatch_checks_probe_hooks_and_cached_words(monkeypatch, corrupt_probe):
    table = _warm(np.full(65536, .0003))
    draw = native._xdem_pcg_offsets
    assert draw is native._stock_xdem_pcg_offsets
    assert native.xdem_indexed_count_offsets is native._stock_xdem_indexed_count_offsets
    calls, actual = [], id(table._p)

    def observe(shots, p, out, *state):
        calls.append(id(p) == actual)
        ok = draw(shots, p, out, *state)
        if ok and corrupt_probe:
            out[-1] += 1
        return ok

    monkeypatch.setattr(native, "_xdem_pcg_offsets", observe)
    _compare(table)
    assert not calls  # A replaced helper must not see the stream.
    monkeypatch.setattr(native, "_stock_xdem_pcg_offsets", observe)
    _compare(table)
    assert calls and calls.count(True) == int(not corrupt_probe)
    calls.clear()
    for halves in (1, 2):  # Pending half, then a cleared flag with a stale uinteger.
        _compare(table, halves=halves)
    assert not any(calls)


def test_no_pcg_trial_without_native_or_supported_numpy(monkeypatch):
    p = np.full(65536, .0003)
    rng = _rng()
    with _backend._without_native():
        assert mx._try_count_offsets(rng, 1024, p) is None
    monkeypatch.setattr(np, "__version__", "2.6.0rc1")
    assert mx._try_count_offsets(rng, 1024, p) is None
    assert rng.bit_generator.state == _rng().bit_generator.state


@needs_words
def test_replaced_count_probe_cannot_mutate_a_rejected_draw(monkeypatch):
    p = np.full(65536, .0003)
    table = _warm(p)
    _compare(table)  # The stock word probe is cached.
    p[-1] = 0.0  # A retained alias invalidates the index and prevents a rebuild.
    generator = _rng()
    saved = generator.bit_generator.state
    seen = []

    def replaced(draw, rng, *args):
        seen.append(rng is generator)
        rng.random()
        return False

    monkeypatch.setattr(mx, "_pcg_counts", replaced)
    assert mx._try_count_offsets(generator, 1024, table._p, table) is None
    assert generator.bit_generator.state == saved
    assert not seen
