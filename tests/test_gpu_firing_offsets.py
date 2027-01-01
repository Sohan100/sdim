"""Host-only controls for ordinary packed files. No GPU driver is needed."""

import numpy as np
import pytest

from sdim import _backend, _gpu_xdem as gpu, _magic_xdem as core

from . import _xdem_text


@pytest.fixture
def native():
    mod = _backend._native()
    if not hasattr(mod, "_stock_xdem_gpu_retry_offsets"):
        pytest.skip("requires native 64-bit GPU count preparation")
    return mod


def _rng(seed):
    return np.random.default_rng(np.random.SeedSequence([13, seed], spawn_key=(3, 0)))


@pytest.mark.parametrize("shots", [16384, 32768, 65536])
def test_large_mixed_counts_against_numpy(native, shots):
    if not core._draws_as_binomial(native.xdem_count_offsets):
        pytest.skip("unsupported NumPy binomial stream")
    p = np.resize(np.array([0.03, 2.2, 4.51, 11.5, 18.3, 29.9]) / shots, 4099)
    high = np.array([30.1, 35.9, 113.47, 211.9, 255.8]) / shots
    p[::64] = np.resize(high, len(p[::64]))
    p.flags.writeable = False
    accepted = 0
    for seed in range(16):
        rng, reference = _rng(seed), _rng(seed)
        first = gpu._large_offsets(rng, shots, p)
        if first is None:
            assert rng.bit_generator.state == reference.bit_generator.state
            continue
        expected = reference.binomial(shots, p)
        assert first.dtype == np.int64 and first.flags.c_contiguous and first[0] == 0
        np.testing.assert_array_equal(np.diff(first), expected)
        assert rng.bit_generator.state == reference.bit_generator.state
        accepted += 1
    assert accepted > 0


def test_large_offsets_rejected_draws_are_transactional(native):
    draw = native._xdem_gpu_firing_offsets
    valid = np.full(4096, 0.0001)
    for n in (0, 8192, 16383, 16385, 32767, 32769, 65535, 65537, 131072):
        assert draw(n, valid, 7, 3, 1, 9) is None
    for p in (valid[:-1], np.full(262145, 0.00001), np.zeros(4096), np.full(4096, np.nan),
              np.full(4096, 30/65536), np.full(4096, 31/65536), np.full(4096, 2**-40),
              np.linspace(0.0001, 0.0002, 4096)):
        assert draw(65536, p, 7, 3, 1, 9) is None
    assert draw(65536, valid, 7, 3, 2, 9) is None
    unaligned = np.ndarray(valid.shape, np.float64, buffer=bytearray(valid.nbytes+1), offset=1)
    unaligned[:] = valid
    try:
        assert draw(65536, unaligned, 7, 3, 1, 9) is None
    except TypeError:
        pass  # the array interface can itself reject the misaligned input

    rng = _rng(9)
    rng.integers(0, 65536, size=1, dtype=np.int64)
    before = rng.bit_generator.state
    assert before["has_uint32"] == 1
    assert gpu._offsets_from_state(draw, rng, 65536, valid) is None
    assert rng.bit_generator.state == before

    # Put the first uniform at the zero-count boundary. A private failure
    # after this draw must still leave the complete original state untouched.
    rng = _rng(17)
    saved = rng.bit_generator.state
    threshold = (1 - float(valid[0])) ** 65536
    saved["state"].update(state=0, inc=(int(threshold * 2**53) << 11) | 1)
    rng.bit_generator.state = saved
    assert gpu._offsets_from_state(draw, rng, 65536, valid) is None
    assert rng.bit_generator.state == saved


@pytest.mark.parametrize("with_obs", [False, True])
def test_large_firing_stream_and_hooks(native, monkeypatch, with_obs):
    text = "error(0.0001) D0 D24" + (" L0" if with_obs else "") + "\n"
    model = _xdem_text.read(text * 4201, sampler_only=True)
    p = model._arrays()[0]
    original = gpu._offsets_from_state
    calls = []

    def observe(draw, rng, shots, rates):
        result = original(draw, rng, shots, rates)
        if rates is p:
            calls.append((shots, result is not None))
        return result

    def compare(n):
        rng, reference = _rng(42), _rng(42)
        got = gpu._plain_fired(model, np.random.default_rng, rng, n, p)
        expected = core._fired(reference, n, p, ranges=True)
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(a, b)
        assert rng.bit_generator.state == reference.bit_generator.state

    monkeypatch.setattr(gpu, "_offsets_from_state", observe)
    for n in (16383, 16384, 32768, 65535, 65536, 65537):
        compare(n)
    if core._draws_as_binomial(native.xdem_count_offsets):
        assert calls == [(16384, True), (32768, True), (65536, True)]
    calls.clear()
    for name in ("_xdem_gpu_firing_offsets", "_stock_xdem_gpu_retry_offsets",
                 "_xdem_pcg_shot_prefix", "xdem_count_offsets"):
        with monkeypatch.context() as change:
            change.setattr(native, name, lambda *a: pytest.fail("replacement called"))
            compare(65536)
    with monkeypatch.context() as change:
        change.setattr(core, "_pcg_hits", lambda *a: pytest.fail("replacement called"))
        compare(65536)
    with _backend._without_native():
        assert gpu._large_offsets(_rng(7), 65536, p) is None

    def legacy(rng, n, rates, *, ranges):
        return core._fired(rng, n, rates, ranges=ranges)

    monkeypatch.setattr(gpu, "_fired", legacy)
    compare(65536)
    assert not calls


def _btpe_case(shots):
    # Make the proposal radius land exactly on a guard boundary before
    # drawing the first uniform. Eight retries must span the whole vector.
    lo, hi = 32 / shots, 128 / shots
    for _ in range(55):
        p = (lo + hi) * 0.5
        span = 2.195 * np.sqrt(shots * p * (1 - p)) - 4.6 * (1 - p)
        if span < 14:
            lo = p
        else:
            hi = p
    rates = np.full(4096, 0.75 / shots)
    rates[[0, 1, 25, 237, 2047, 2049, 4093, 4095]] = hi
    return rates


@pytest.mark.parametrize("shots", [16384, 32768, 65536])
def test_retry_btpe_uses_exact_state_at_each_line(native, shots):
    draw = native._xdem_gpu_firing_offsets
    p = _btpe_case(shots)
    calls = []

    def retry(*args):
        result = gpu._retry_btpe(*args)
        calls.append(result[0])
        return result

    def observe(*args):
        assert args[-1] is gpu._RETRY_BTPE
        return draw(*args[:-1], retry)

    for seed in (1, 123, 0xBEEF):
        calls.clear()
        ours, reference = _rng(seed), _rng(seed)
        # The two consumed uint32s leave a stale but legal buffered word.
        for rng in (ours, reference):
            rng.integers(2**32, size=2, dtype=np.uint32)
        saved = ours.bit_generator.state
        first = gpu._offsets_from_state(observe, ours, shots, p)
        expected = reference.binomial(shots, p)
        np.testing.assert_array_equal(np.diff(first), expected)
        np.testing.assert_array_equal(calls, expected[shots * p > 30])
        assert ours.bit_generator.state == reference.bit_generator.state

        # A ninth refusal must discard even the eight successful retries.
        ours.bit_generator.state = saved
        extra = p.copy()
        extra[-2] = p[0]
        calls.clear()
        assert gpu._offsets_from_state(observe, ours, shots, extra) is None
        assert len(calls) == 8 and ours.bit_generator.state == saved


def test_retry_btpe_failure_is_transactional(native, monkeypatch):
    shots = 65536
    p = _btpe_case(shots)
    rng = _rng(3)
    saved = rng.bit_generator.state
    draw = native._xdem_gpu_firing_offsets

    def attempt(callback):
        def intercept(*args):
            return draw(*args[:-1], callback)

        return gpu._offsets_from_state(intercept, rng, shots, p)

    def cancel(*args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        attempt(cancel)
    assert rng.bit_generator.state == saved
    for invalid in (None, (), (1, 2), (-1, 0, 0), (shots+1, 0, 0), (1, 0, 2**64)):
        assert attempt(lambda *args: invalid) is None
        assert rng.bit_generator.state == saved
    monkeypatch.setattr(gpu, "_retry_btpe", cancel)
    assert gpu._large_offsets(rng, shots, p) is None
    assert rng.bit_generator.state == saved
