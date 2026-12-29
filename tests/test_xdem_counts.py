"""Guarded binomial counts for compact xDEM. A refused attempt must leave the stream untouched."""

import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

_NATIVE = getattr(_backend._native(), "xdem_count_offsets", None)
needs_native = pytest.mark.skipif(_NATIVE is None, reason="needs the native xDEM count helper")
_parts = np.__version__.split(".")
_version = tuple(map(int, _parts)) if len(_parts) == 3 and all(x.isdecimal() for x in _parts) else ()
_supported = (1, 23, 2) <= _version < (1, 27, 0) or (2, 0, 0) <= _version < (2, 6, 0)
needs_index = pytest.mark.skipif(_NATIVE is None or not _supported, reason="needs native binomial draws")


def _rng():
    return np.random.Generator(np.random.PCG64(43))


@pytest.mark.parametrize("shots", [2, 61, 1024, 12000])
def test_counts_match_numpy_and_keep_the_next_draw(shots):
    p = np.tile([0.0001, 0.0003, 0.001, 0.002], 64)
    if shots >= 61:
        edge = 30 / shots
        p[[5, 17, 101, 255]] = [np.nextafter(edge, 0), edge, np.nextafter(edge, 1), 0.5]
    a, b = _rng(), _rng()
    for rng in (a, b):
        rng.integers(0, 7, dtype=np.uint32)    # leave half of a word for the next integer draw
    first = mx._try_count_offsets(a, shots, p)
    if _NATIVE is None or not _supported:
        assert first is None and a.bit_generator.state == b.bit_generator.state
        return
    assert first is not None and first.dtype == np.int64 and first[0] == 0
    np.testing.assert_array_equal(np.diff(first), b.binomial(shots, p))
    assert a.bit_generator.state == b.bit_generator.state


def test_count_guard_refuses_incompatible_inputs_without_drawing():
    class Custom(np.random.Generator):
        pass

    p = np.full(64, 0.001)
    for rng in (Custom(np.random.PCG64(43)), np.random.Generator(np.random.PCG64DXSM(43))):
        before = rng.bit_generator.state
        assert mx._try_count_offsets(rng, 1024, p) is None
        assert rng.bit_generator.state == before
    rng = _rng()
    before = rng.bit_generator.state
    for shots in (1, 12001, np.int64(1024)):
        assert mx._try_count_offsets(rng, shots, p) is None
    for rates in (p[:0], p[::2], p.reshape(8, 8), p.astype(np.float32), np.arange(1, 66) / 65536,
                  np.r_[p, 0.], np.r_[p, 0.51], np.r_[p, 0.1, 0.1, 0.1]):
        assert mx._try_count_offsets(rng, 1024, rates) is None
    with _backend._without_native():
        assert mx._try_count_offsets(rng, 1024, p) is None
    assert rng.bit_generator.state == before


def test_draws_around_the_boundary_between_one_and_two_events():
    u = _rng().random(64)
    i = np.flatnonzero((u > 0.75) & (u < 0.99))[0]
    p = np.full(len(u), 0.001)
    for delta in (0., -1e-8, 1e-8):
        # For two shots the probability of at most one event is 1 - p**2.
        p[i] = np.sqrt(1 - u[i] - delta)
        a, b = _rng(), _rng()
        got = mx._try_count_offsets(a, 2, p)
        if not delta or _NATIVE is None or not _supported:
            assert got is None
        else:
            assert got is not None
            counts = np.diff(got)
            assert counts[i] == (2 if delta < 0 else 1)
            np.testing.assert_array_equal(counts, b.binomial(2, p))
        assert a.bit_generator.state == b.bit_generator.state


def test_uncertain_count_replays_the_entire_draw_and_late_nan_raises():
    a, b = _rng(), _rng()
    p = np.full(65536, 0.0001)
    # Put draw 17 at the boundary between zero and one event, after 16 trial draws.
    p[16] = 1 - _rng().random(17)[-1] ** (1 / 1024)
    if _NATIVE is not None:
        trial = _rng()
        assert not _NATIVE(trial.bit_generator.capsule, trial.binomial, 1024, p, np.empty(len(p) + 1, np.int64))
    assert mx._try_count_offsets(a, 1024, p) is None
    assert a.bit_generator.state == b.bit_generator.state
    got = mx._fired(a, 1024, p, ranges=True, _compact=True)
    want = mx._fired(b, 1024, p, ranges=True)
    for x, y in zip(got, want, strict=True):
        np.testing.assert_array_equal(x, y)
    assert a.bit_generator.state == b.bit_generator.state
    p[-1] = np.nan
    with pytest.raises(ValueError):
        mx._fired(a, 1024, p, ranges=True, _compact=True)
    assert a.bit_generator.state == b.bit_generator.state


@needs_native
def test_native_counts_refuse_overlap_before_writing_or_drawing():
    indexed = _backend._native().xdem_indexed_count_offsets
    rng = _rng()
    data = np.full(128, 0.001)
    original = data.copy()
    other = _rng()
    index = indexed(other.bit_generator.capsule, other.binomial, 1024, data[:64], np.empty(65, np.int64), None)
    assert index is not None
    for rates, first in ((data[:64], data[1:66]), (data[64:], data[:65])):
        assert not _NATIVE(rng.bit_generator.capsule, rng.binomial, 1024, rates, first.view(np.int64))
        assert indexed(rng.bit_generator.capsule, rng.binomial, 1024, rates, first.view(np.int64), index) is None
        np.testing.assert_array_equal(data, original)
    assert rng.bit_generator.state == _rng().bit_generator.state


@needs_native
def test_native_counts_delegate_large_means_in_order_and_propagate_errors():
    rng = _rng()
    p = np.full(64, 0.001)
    p[[0, 41]] = [30 / 1024, 0.5]
    out = np.empty(len(p) + 1, dtype=np.int64)
    calls = []

    def draw(n, rate):
        calls.append((n, rate))
        return rng.binomial(n, rate)

    assert _NATIVE(rng.bit_generator.capsule, draw, 1024, p, out)
    assert calls == [(1024, p[0]), (1024, p[41])]
    if _supported:
        np.testing.assert_array_equal(np.diff(out), _rng().binomial(1024, p))
    for value in (-1, 1025):
        assert not _NATIVE(rng.bit_generator.capsule, lambda *_: value, 1024, p, out)

    def interrupt(n, rate):
        raise TimeoutError("interrupted count")

    with pytest.raises(TimeoutError, match="interrupted count"):
        _NATIVE(rng.bit_generator.capsule, interrupt, 1024, p, out)


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    path = tmp_path_factory.mktemp("counts") / "plain.xdem"
    path.write_text("xdem 1 detectors 73 observables 9 gauge 0 hidden 0 tc 65536\n"
                    + "error(0.0001) D0 D72 L0\nerror(0.0003) D7 L8\n" * 32768)
    return mx.XdemModel.from_file(path, sampler_only=True), mx.XdemModel.from_file(path)


def test_only_compact_plain_samples_use_the_count_lookup(plain, monkeypatch):
    compact, full = plain
    original = mx._try_count_offsets
    used = []

    def track(rng, shots, p):
        result = original(rng, shots, p)
        used.append(result is not None)
        return result

    monkeypatch.setattr(mx, "_try_count_offsets", track)
    want = full.sample(257, seed=73, postselect=[0])
    assert not used
    for packed in (False, True):
        got = compact.sample(257, seed=73, bit_packed=packed, postselect=[0])
        for x, y in zip(got[:2], want[:2], strict=True):
            np.testing.assert_array_equal(x, np.packbits(y, axis=1, bitorder="little") if packed else y)
        assert got[2] == want[2]
    if _NATIVE is not None and _supported:
        assert used == [True, True]
    else:
        assert not any(used)


@needs_index
def test_rate_index_checks_aliases_and_delegated_frequencies():
    p = np.full(128, .0003)
    p[:4] = 30 / 1024
    view = p.view()
    view.flags.writeable = False
    table = mx._LineTable(view, np.zeros(129, np.int64), np.empty(0, np.int64), {})

    def check(shots, *, decline=False):
        a, b = _rng(), _rng()
        for rng in (a, b):
            rng.integers(2**32, dtype=np.uint32)
        first = mx._try_count_offsets(a, shots, view, table)
        if decline:
            assert first is None
        else:
            assert first is not None
            np.testing.assert_array_equal(np.diff(first), b.binomial(shots, view))
        assert a.bit_generator.state == b.bit_generator.state
        return table._rate_index

    saved = check(128)
    assert saved is not None and check(1024) is saved  # exactly 1/32 delegated
    p[[0, -1]] = p[[-1, 0]]    # same frequencies, different line order
    changed = check(1024)
    assert changed is not saved
    p[0] = p[1]
    changed = check(1023)
    assert check(1024, decline=True) is changed      # 5/128 delegated
    p[-1] = np.nan
    assert check(128, decline=True) is changed
    p[:] = np.arange(1, 129) / 65536
    assert check(128, decline=True) is changed


@needs_index
@pytest.mark.parametrize("lane", range(4))
def test_count_groups_handle_late_boundaries_and_rate_edits(lane):
    # Exercise all four tail lengths and all four positions of a boundary bucket.
    n = 128 + lane
    p = np.full(n, .0003)
    view = p.view()
    view.flags.writeable = False
    table = mx._LineTable(view, np.zeros(n + 1, np.int64), np.empty(0, np.int64), {})

    def run(shots, refuse=False):
        a, b = _rng(), _rng()
        for rng in (a, b):
            rng.integers(2**32, dtype=np.uint32)
        first = mx._try_count_offsets(a, shots, view, table)
        if refuse:
            assert first is None
        else:
            assert first is not None and first[0] == 0
            np.testing.assert_array_equal(np.diff(first), b.binomial(shots, view))
        assert a.bit_generator.state == b.bit_generator.state
        np.testing.assert_array_equal(a.integers(2**32, size=7, dtype=np.uint32),
                                      b.integers(2**32, size=7, dtype=np.uint32))

    run(1024)
    index = table._rate_index
    gen = _rng()
    gen.integers(2**32, dtype=np.uint32)
    i = 120 + lane
    p[i] = 1 - gen.random(i + 1)[i] ** (1 / 1024)
    run(1024, refuse=True)
    assert table._rate_index is index
    p[i] = .0003
    p[-1] = 30 / 1024
    run(1024)  # The newly built index delegates the last line.
    assert table._rate_index is not index
    run(1023)  # Now every line in the same index uses inversion.
    run(1024)


@needs_index
def test_warm_index_respects_native_hook_and_numpy_version(plain, monkeypatch):
    model, _ = plain
    expected = model.sample(257, seed=7, bit_packed=True)
    table = model.lines
    index = table._rate_index
    assert index is not None
    calls = []

    def draw(generator, binomial, shots, p, first):
        if p is table._p:
            calls.append(shots)
        return _NATIVE(generator, binomial, shots, p, first)

    with monkeypatch.context() as patch:
        patch.setattr(_backend._native(), "xdem_count_offsets", draw)
        got = model.sample(257, seed=7, bit_packed=True)
    assert calls == [257] and table._rate_index is index
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    with monkeypatch.context() as patch:
        patch.setattr(_backend._native(), "xdem_indexed_count_offsets", lambda *args: False)
        a = _rng()
        assert mx._try_count_offsets(a, 257, table._p, table) is None
        assert a.bit_generator.state == _rng().bit_generator.state and table._rate_index is index
    monkeypatch.setattr(np, "__version__", "3.0.0")
    a = _rng()
    assert mx._try_count_offsets(a, 257, table._p, table) is None
    assert a.bit_generator.state == _rng().bit_generator.state


@needs_index
def test_concurrent_first_draws_share_an_index_without_pickling_it(plain, monkeypatch):
    compact, _ = plain
    table = pickle.loads(pickle.dumps(compact.lines))
    assert table._rate_index is None
    before = pickle.dumps(table)
    model = mx.XdemModel(73, 9, tc=len(table), lines=table, extended=True)
    shots = (128, 1024)
    expected = [compact.sample(n, seed=19, bit_packed=True) for n in shots]
    native = _backend._native()
    indexed = native.xdem_indexed_count_offsets
    ready = Barrier(len(shots))

    def together(*args):
        assert args[-1] is None
        ready.wait(timeout=30)
        return indexed(*args)

    with monkeypatch.context() as patch, ThreadPoolExecutor(len(shots)) as pool:
        patch.setattr(native, "xdem_indexed_count_offsets", together)
        jobs = [pool.submit(model.sample, n, seed=19, bit_packed=True) for n in shots]
        for job, want in zip(jobs, expected, strict=True):
            for a, b in zip(job.result(), want, strict=True):
                np.testing.assert_array_equal(a, b)
    index = table._rate_index
    assert index is not None and pickle.dumps(table) == before
    for a, b in zip(model.sample(shots[0], seed=19, bit_packed=True), expected[0], strict=True):
        np.testing.assert_array_equal(a, b)
    assert table._rate_index is index and pickle.loads(pickle.dumps(model)).lines._rate_index is None


def test_compact_sample_preserves_fired_hook_and_shared_generator(plain, monkeypatch):
    compact, _ = plain
    original = mx._fired
    calls = []

    def hooked(rng, shots, p, *, ranges=False):
        calls.append(ranges)
        return original(rng, shots, p, ranges=ranges)

    monkeypatch.setattr(mx, "_try_count_offsets", lambda *args: pytest.fail("unexpected trial draw"))
    with monkeypatch.context() as patch:
        patch.setattr(mx, "_fired", hooked)
        compact.sample(257, seed=73, bit_packed=True)
    assert calls == [True]

    # A replaced factory can return a shared generator even of the exact stock types.
    a, b = _rng(), _rng()
    monkeypatch.setattr(mx, "_native_redraw", lambda: None)
    monkeypatch.setattr(np.random, "default_rng", lambda seed: a)
    compact.sample(257, seed=73, bit_packed=True)
    original(b, 257, compact.lines.p, ranges=True)
    assert a.bit_generator.state == b.bit_generator.state


def test_compact_sample_checks_fired_identity_without_calling_equality(plain, monkeypatch):
    compact, _ = plain
    original = mx._fired
    calls = []

    class Draw:
        def __eq__(self, other):
            pytest.fail("a drawing hook must not be compared by value")

        def __call__(self, rng, shots, p, *, ranges=False):
            calls.append(ranges)
            return original(rng, shots, p, ranges=ranges)

    monkeypatch.setattr(mx, "_fired", Draw())
    compact.sample(1024, seed=23, bit_packed=True)
    assert calls == [True]


def test_compact_sample_preserves_a_factory_replaced_before_import(plain, monkeypatch):
    import importlib.util
    import sys
    from io import StringIO

    # Load a separate copy so the replacement predates its first import.
    compact, _ = plain
    shared = _rng()
    with monkeypatch.context() as patch:
        patch.setattr(np.random, "default_rng", lambda seed: shared)
        spec = importlib.util.spec_from_file_location("sdim._custom_xdem", mx.__file__)
        other = importlib.util.module_from_spec(spec)
        patch.setitem(sys.modules, spec.name, other)
        spec.loader.exec_module(other)
        patch.setattr(other, "_try_count_offsets", lambda *args: pytest.fail("unexpected trial draw"))
        text = "xdem 1 detectors 2 observables 1 gauge 0 hidden 0 tc 65536\n"
        model = other._read_stream(StringIO(text + "error(0.0001) D0 D1 L0\n" * compact.num_lines))
        assert model.sampler_only
        model.sample(257, seed=73, bit_packed=True)


def test_count_probe_ignores_replacements_and_declines_unknown_numpy(monkeypatch):
    rng = _rng()
    with monkeypatch.context() as patch:
        patch.setattr(np.random, "PCG64", lambda *args: pytest.fail("unexpected constructor"))
        assert mx._try_count_offsets(rng, 1024, np.full(64, .001)) is None
    for version in ("2.5.5+local", "2.6.0rc1", "3.0.0"):
        monkeypatch.setattr(np, "__version__", version)
        assert not mx._draws_as_binomial(lambda *args: pytest.fail("unexpected probe"))


def test_compact_sample_with_custom_native_shots(plain, monkeypatch):
    compact, _ = plain

    class Capture:
        @property
        def __func__(self):
            pytest.fail("a replaced sampler must not be inspected")

        def __call__(self, shots, root, rng, *args):
            self.rng = rng

    capture = Capture()
    monkeypatch.setattr(mx, "_try_count_offsets", lambda *args: pytest.fail("unexpected trial draw"))
    monkeypatch.setattr(compact, "_native_shots", capture)
    compact.sample(257, seed=73, bit_packed=True)
    assert type(capture.rng) is np.random.Generator


def test_count_helper_registered():
    assert _backend._native() is None or callable(_NATIVE)


@needs_native
@pytest.mark.parametrize("wrong", ["stream", "value"])
def test_count_probe_detects_incompatible_native_draw(monkeypatch, wrong):
    def incompatible(generator, binomial, shots, p, out):
        assert _NATIVE(generator, binomial, shots, p, out)
        if wrong == "stream":
            binomial.__self__.random()
        else:
            out[-1] += 1
        return True

    monkeypatch.setattr(_backend._native(), "xdem_count_offsets", incompatible)
    assert not mx._draws_as_binomial(incompatible)
    rng = _rng()
    assert mx._try_count_offsets(rng, 1024, np.full(64, .001)) is None
    assert rng.bit_generator.state == _rng().bit_generator.state


@needs_native
def test_last_rate_can_delegate():
    p = np.arange(1, 65) / 65536
    p[-1] = .125
    a, b = _rng(), _rng()
    first = mx._try_count_offsets(a, 1024, p)
    if not _supported:
        assert first is None
        return
    assert first is not None
    np.testing.assert_array_equal(np.diff(first), b.binomial(1024, p))
    assert a.bit_generator.state == b.bit_generator.state


@pytest.mark.parametrize("python_redraw", [False, True])
def test_few_hits_can_index_by_shot_instead_of_sorting(monkeypatch, python_redraw):
    shots = 12000
    p = np.full(65536, 1e-14)
    p[1234] = .0225
    a, b = _rng(), _rng()
    if python_redraw:
        monkeypatch.setattr(mx, "_native_redraw", lambda: None)
    got = mx._fired(a, shots, p, ranges=True, _compact=True)
    want = mx._fired(b, shots, p, ranges=True)
    assert 1 < len(got[0]) and not mx._index_by_shot(shots, len(got[0]))
    for x, y in zip(got, want, strict=True):
        np.testing.assert_array_equal(x, y)
    assert a.bit_generator.state == b.bit_generator.state
