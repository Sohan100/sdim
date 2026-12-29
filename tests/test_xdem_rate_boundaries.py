"""Compact xDEM rate limits, PCG64 draw order and refusal at high shot counts."""

import pickle

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


native = _backend._native()
_parts = np.__version__.split(".")
_version = tuple(map(int, _parts)) if len(_parts) == 3 and all(x.isdecimal() for x in _parts) else ()
_supported = (1, 23, 2) <= _version < (1, 27, 0) or (2, 0, 0) <= _version < (2, 6, 0)
pytestmark = pytest.mark.skipif(native is None or not _supported or np.dtype(np.intp).itemsize < 8,
                                reason="needs native 64-bit PCG64 counts and a supported NumPy")


def _rng(seed=43):
    return np.random.Generator(np.random.PCG64(seed).advance(2**71 + 9))


def _table(p):
    view = p.view()
    view.flags.writeable = False
    return mx._LineTable(view, np.zeros(len(p) + 1, np.int64), np.empty(0, np.int64), {})


def _check(table, shots, *, decline=False, halves=0, seed=43):
    a, b = _rng(seed), _rng(seed)
    for rng in (a, b):
        for _ in range(halves):
            rng.integers(2**32, dtype=np.uint32)
    previous = table._rate_index
    first = mx._try_count_offsets(a, shots, table._p, table)
    if decline:
        assert first is None and table._rate_index is previous
    else:
        assert first is not None and first[0] == 0 and table._rate_index is not None
        np.testing.assert_array_equal(np.diff(first), b.binomial(shots, table._p))
    assert a.bit_generator.state == b.bit_generator.state
    np.testing.assert_array_equal(a.integers(2**32, size=7, dtype=np.uint32),
                                  b.integers(2**32, size=7, dtype=np.uint32))
    return table._rate_index


def _words(table, shots):
    state = _rng().bit_generator.state["state"]
    words = [w for key in ("state", "inc") for w in (state[key] % 2**64, state[key] >> 64)]
    out = np.empty(len(table._p) + 1, np.int64)
    if native._xdem_pcg_offsets(shots, table._p, out, table._rate_index, *words):
        return out
    return None


@pytest.mark.parametrize(("lines", "shots", "allowed"), [
    (65535, 12000, True), (65535, 12001, False), (65536, 12001, True),
    (65537, 32767, True), (65538, 32768, True), (65539, 32768, True), (65536, 32769, False),
])
def test_rate_limits_and_four_way_tails(lines, shots, allowed):
    rates = np.resize(np.linspace(0.01, 29.99, 64) / shots, lines)
    table = _table(rates)
    if not allowed:
        _check(table, shots, decline=True)
        rng = _rng()
        out = np.full(lines + 1, -1, np.int64)
        assert not native.xdem_count_offsets(rng.bit_generator.capsule, rng.binomial, shots, rates, out)
        assert np.all(out == -1) and rng.bit_generator.state == _rng().bit_generator.state
        _check(table, 12000)
        assert _words(table, shots) is None
        return
    index = _check(table, shots)
    first = _words(table, shots)
    assert first is not None and first[0] == 0
    np.testing.assert_array_equal(np.diff(first), _rng().binomial(shots, rates))
    for halves in (0, 1, 2):
        assert _check(table, shots, halves=halves) is index


@pytest.mark.parametrize(("shots", "divisor"), [(12000, 32), (12001, 24), (32768, 24)])
def test_large_mean_cap_on_fresh_and_cached_rates(shots, divisor):
    rates = np.full(65536, 0.001 / shots)
    cap = len(rates) // divisor
    edge = 30 / shots
    rates[-cap:] = edge
    rates[0], rates[-1] = np.nextafter(edge, 0.), np.nextafter(edge, 1.)
    table = _table(rates)
    index = _check(table, shots)
    assert _check(table, shots) is index
    assert _words(table, shots) is None
    rates[0] = edge
    _check(_table(rates), shots, decline=True)
    _check(table, shots, decline=True)
    # One fewer shot moves the same cap + 1 lines back into inversion.
    assert _check(table, shots - 1) is not index
    _check(table, shots, decline=True)


def test_changed_alias_rejects_each_lane_and_scalar_tail():
    rates = np.full(65539, 1e-6)
    table = _table(rates)
    index = _check(table, 32768)
    for i in (0, 65533, 65534, 65535, 65536, 65537, 65538):
        rates[i] = 0.0003
        assert _words(table, 32768) is None
        updated = _check(table, 32768)
        assert updated is not index
        index = updated
    rates[-1] = np.nan
    assert _words(table, 32768) is None
    _check(table, 32768, decline=True)


def test_late_uncertainty_replays_all_shot_ids():
    shots = 32768
    rates = np.full(65539, 1e-6)
    rates[-1] = 1 - _rng().random(len(rates))[-1] ** (1 / shots)
    table = _table(rates)
    _check(table, shots, seed=11)
    assert _words(table, shots) is None
    _check(table, shots, decline=True)
    a, b = _rng(), _rng()
    actual = mx._fired(a, shots, table._p, ranges=True, _compact=True, _table=table)
    reference = mx._fired(b, shots, rates, ranges=True)
    for x, y in zip(actual, reference, strict=True):
        np.testing.assert_array_equal(x, y)
    assert a.bit_generator.state == b.bit_generator.state


def test_sparse_packed_high_shots_match_fallback(tmp_path, monkeypatch):
    path = tmp_path / "sparse.xdem"
    path.write_text("xdem 1 detectors 73 observables 9 gauge 0 hidden 0 tc 65536\n"
                    + "error(0.000001) D0 D72 L0\nerror(0.000002) D7 L8\n" * 32768, encoding="ascii")
    model = mx.XdemModel.from_file(path, sampler_only=True)
    monkeypatch.setattr(_backend, "native_isa", lambda: "avx2")
    for shots in (12001, 32768, 32769):
        with monkeypatch.context() as patch:
            patch.setattr(mx, "_try_count_offsets", lambda *args: None)
            patch.setattr(_backend, "native_isa", lambda: "sse2")
            expected = model.sample(shots, seed=173, bit_packed=True)
        actual = model.sample(shots, seed=173, bit_packed=True)
        assert model.lines._rate_index is not None
        for x, y in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("compact", [False, True])
def test_plain_reader_reuses_array_counts_until_edit(tmp_path, compact):
    from sdim import shift

    body = "error(0.0001) D0 D8 L0\nerror(0.0003) D1 D17 L2\n" * 32768
    text = "xdem 1 detectors 18 observables 3 gauge 0 hidden 0 tc 65536\n" + body
    ref = shift.loads(text, sampler_only=True)
    file = tmp_path / "model.dem"
    file.write_text(body, encoding="utf-8")
    model = shift.load(file, sampler_only=compact)
    assert model.format == "dem" and not model.sampler_only
    if type(model._line_view()) is not mx._FullView:
        pytest.skip("native lazy reader unavailable")
    for seed, n in enumerate((32, 1024, 12001, 16384, 32769)):
        opts = dict(seed=seed, bit_packed=True, threads=1, postselect=[0, 1])
        got, expected = model.sample(n, **opts), ref.sample(n, **opts)
        assert got[2] == expected[2]
        for actual, want in zip(got[:2], expected[:2], strict=True):
            np.testing.assert_array_equal(actual, want)
        assert "lines" not in model.__dict__ and model._line_view()._rate_index is not None
    assert isinstance(model.lines, list)
    model.lines[:] = [mx.XdemLine(1., frozenset({1, 20}))]
    for packed in (True, False):
        got = model.sample(9, bit_packed=packed, seed=5)
        expected = shift.loads("error(1) D1 L2\ndetector D17\n").sample(9, bit_packed=packed, seed=5)
        for actual, want in zip(got, expected, strict=True):
            np.testing.assert_array_equal(actual, want)


@pytest.mark.parametrize("lines", [65535, 65536])
def test_plain_reader_boundary_matches_numpy(lines):
    from sdim import shift

    pair = "error(0.0001) D0\nerror(0.0003) D8 L2\n"
    model = shift.loads(pair * (lines // 2) + "error(0.0001) D0\n" * (lines % 2), sampler_only=True)
    assert type(model._line_view()) is mx._FullView and not model.sampler_only

    # Independent seeded oracle. Draw all counts, then all shot IDs, then
    # redraw the lines with duplicate IDs in file order, just as specified.
    shots, seed = 257, 37
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    counts = rng.binomial(shots, np.resize([0.0001, 0.0003], lines))
    ends = np.cumsum(counts)
    hits = rng.integers(shots, size=int(ends[-1]), dtype=np.int64)
    for i in np.flatnonzero(counts > 1):
        row = hits[ends[i] - counts[i]:ends[i]]
        if len(np.unique(row)) != len(row):
            row[:] = rng.choice(shots, size=len(row), replace=False)
    det, obs = np.zeros((shots, 9), np.uint8), np.zeros((shots, 3), np.uint8)
    np.bitwise_xor.at(det, (hits, np.repeat(np.arange(lines) % 2 * 8, counts)), 1)
    obs[:, 2] = det[:, 8]
    for packed in (False, True):
        got = model.sample(shots, seed=seed, bit_packed=packed)
        for a, expected in zip(got, (det, obs), strict=True):
            np.testing.assert_array_equal(a, np.packbits(expected, axis=1, bitorder="little") if packed else expected)
        assert "lines" not in vars(model)
        assert (model._line_view()._rate_index is not None) == (lines == 65536)


def test_plain_reader_pickle_drops_warm_index():
    from sdim import shift

    model = shift.loads("error(0.0001) D0 L0\n" * 65536, sampler_only=True)
    expected = model.sample(257, seed=41, bit_packed=True)
    assert model._line_view()._rate_index is not None
    payload = pickle.dumps(model)
    del model
    restored = pickle.loads(payload)
    assert restored.format == "dem" and type(restored.lines) is list and "_view" not in vars(restored)
    for a, b in zip(restored.sample(257, seed=41, bit_packed=True), expected, strict=True):
        np.testing.assert_array_equal(a, b)
    restored.lines[0].p = 0.5
    assert restored.lines[0].p == 0.5 and restored.lines[1].p == 0.0001
