"""Independent NumPy oracle and refusal checks for the compact xDEM timing trial."""
import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

native = _backend._native()
pytestmark = pytest.mark.skipif(
    not hasattr(native, "_xdem_pcg_bytes") or _backend.native_isa() not in ("avx2", "avx512"),
    reason="requires the AVX2 compact trial")


def _rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def _table(shots, tail=3):
    n = 65536 + tail
    rates = np.resize(np.array([.02, .03, .10, .45, .23, .40, .15, .70]) / shots, n)
    rates[::257] = 1 / shots
    pattern = ([], [0], [0, 8], [7, 8, 72], [0, 1, 7, 72], [1, 7, 73],
               [72, 73, 81], [1, 8, 17, 19, 72, 81], [73], [73, 81], [72, 72])
    widths = np.resize(np.array(list(map(len, pattern)), np.int64), n)
    ptr = np.r_[np.int64(0), widths.cumsum()]
    idx = np.resize(np.array(sum(pattern, []), np.int64), int(ptr[-1]))
    view = rates.view()
    view.flags.writeable = False
    table = mx._LineTable(view, ptr, idx, {})
    if not mx._draws_as_binomial(native.xdem_count_offsets) or mx._native_redraw() is None:
        pytest.skip("installed NumPy draws are not supported")
    assert mx._try_count_offsets(_rng(713), shots, table._p, table) is not None
    assert table._rate_index is not None
    return table, rates


def _blank(shots):
    return np.zeros((shots, 10), np.uint8), np.zeros((shots, 2), np.uint8)


def _trial(rng, shots, table, out):
    return mx._sample_byte_counts(rng, shots, table._p, table, *out, 73, table._ptr, table._idx)


def _oracle(rng, shots, table):
    counts = rng.binomial(shots, table._p)
    starts = np.r_[np.int64(0), counts.cumsum()]
    hits = rng.integers(shots, size=int(starts[-1]), dtype=np.int64)
    redraws = 0
    for i in np.flatnonzero(counts > 1):
        part = hits[starts[i]:starts[i+1]]
        if len(set(part.tolist())) != len(part):
            part[:] = rng.choice(shots, len(part), replace=False)
            redraws += 1
    lines = np.repeat(np.arange(len(counts)), counts)
    widths = np.diff(table._ptr)[lines]
    destinations = np.repeat(hits, widths)
    starts = table._ptr[lines] - (widths.cumsum() - widths)
    ids = table._idx[np.repeat(starts, widths) + np.arange(len(destinations))]
    bits = np.zeros((shots, 82), np.uint8)
    np.bitwise_xor.at(bits, (destinations, ids), 1)
    return tuple(np.packbits(a, axis=1, bitorder="little") for a in (bits[:, :73], bits[:, 73:])), redraws


@pytest.mark.parametrize("shots,tail", [(2, 0), (32, 1), (512, 3), (1000, 31), (1024, 63)])
def test_compact_matches_uncompressed_numpy(shots, tail):
    table, _ = _table(shots, tail)
    actual, oracle = _rng(49), _rng(49)
    out = _blank(shots)
    assert _trial(actual, shots, table, out)
    expected, redraws = _oracle(oracle, shots, table)
    if shots <= 32:
        assert redraws
    assert actual.bit_generator.state == oracle.bit_generator.state
    for a, b in zip(out, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(actual.bit_generator.random_raw(9), oracle.bit_generator.random_raw(9))


def test_compact_fallback_and_mutated_columns(monkeypatch):
    shots = 32
    table, rates = _table(shots)
    rng = _rng(47)
    before = rng.bit_generator.state
    out = _blank(shots)
    for owner, name in [
        (native, "xdem_count_offsets"), (native, "xdem_indexed_count_offsets"),
        (native, "_xdem_pcg_offsets"), (native, "_xdem_pcg_shot_prefix"),
        (native, "_xdem_pcg_bytes"), (native, "_xdem_apply_bytes"),
        (native, "xdem_repeats"), (native, "_xdem_sparse_repeats"),
        (native, "xdem_redraw"), (native, "xor_xdem_ranges"), (native, "_xor_xdem_sparse"),
        (mx, "_pcg_counts"), (mx, "_pcg_hits"), (mx, "_try_count_offsets"),
        (mx, "_native_redraw"), (mx, "_hits_compatible"),
    ]:
        with monkeypatch.context() as change:
            change.setattr(owner, name, lambda *a: pytest.fail("bypassed replacement guard"))
            assert not _trial(rng, shots, table, out), name
    with monkeypatch.context() as change:
        change.setattr(np, "__version__", "2.6.0rc1")
        assert not _trial(rng, shots, table, out)
    rates[[1, -1]] = rates[[-1, 1]]
    assert not _trial(rng, shots, table, out)
    assert rng.bit_generator.state == before and not any(a.any() for a in out)
    rates[[1, -1]] = rates[[-1, 1]]
    table._idx[::3] = 81
    assert _trial(rng, shots, table, out)
    expected, _ = _oracle(_rng(47), shots, table)
    for a, b in zip(out, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_compact_private_layout_rejects_overlap_and_invalid_ranges():
    shots = 32
    table, _ = _table(shots)
    rng = _rng(71)
    state = rng.bit_generator.state["state"]
    words = tuple(v for key in ("state", "inc") for v in (state[key] % 2**64, state[key] >> 64))
    draw = native._xdem_pcg_bytes(shots, table._p, table._rate_index, *words)
    assert draw is not None
    counts = _rng(71).binomial(shots, table._p)
    assert draw.hits == counts.sum()
    assert native._xdem_pcg_bytes(1025, table._p, table._rate_index, *words) is None
    assert native._xdem_pcg_bytes(128, table._p, table._rate_index, *words) is None
    bad = np.zeros(draw.hits, np.int64)
    out = _blank(shots)
    cap = rng.bit_generator.capsule
    before = rng.bit_generator.state
    for a in (bad, table._ptr, table._idx):
        det = a.view(np.uint8)[:shots*10].reshape(shots, 10)
        with pytest.raises(ValueError, match="overlap"):
            native._xdem_apply_bytes(cap, draw, bad, det, out[1], 73, table._ptr, table._idx)
    with pytest.raises(ValueError, match="byte draw"):
        native._xdem_apply_bytes(cap, draw, bad[:-1], *out, 73, table._ptr, table._idx)
    odd = np.zeros(8*draw.hits+1, np.uint8)[1:].view(np.int64)
    with pytest.raises(ValueError, match="byte draw"):
        native._xdem_apply_bytes(cap, draw, odd, *out, 73, table._ptr, table._idx)
    assert rng.bit_generator.state == before
    ids = np.zeros(len(counts), np.int64)
    ptr = np.arange(len(counts)+1, dtype=np.int64)
    first = int(np.flatnonzero(counts)[0])
    ids[first] = -1
    with pytest.raises(IndexError, match="target out of bounds"):
        native._xdem_apply_bytes(cap, draw, bad, *out, 73, ptr, ids)
    ids[first] = 0
    bad[0] = shots
    with pytest.raises(IndexError, match="shot out of bounds"):
        native._xdem_apply_bytes(cap, draw, bad, *out, 73, ptr, ids)
    ptr[first+1] = len(ids)+1
    bad[0] = 0
    with pytest.raises(ValueError, match="invalid XDEM target range"):
        native._xdem_apply_bytes(cap, draw, bad, *out, 73, ptr, ids)


@pytest.mark.parametrize("shots", [32, 1024])
def test_public_compact_selected_matches_stock(tmp_path, monkeypatch, shots):
    path = tmp_path / "test.xdem"
    path.write_text("xdem 1 detectors 73 observables 9 gauge 0 hidden 0 tc 65536\n"
                    + "error(0.0001) D0 D72 L0\nerror(0.0005) D7 L8\n" * 32768, encoding="ascii")
    model = mx.XdemModel.from_file(path, sampler_only=True)
    if not mx._draws_as_binomial(native.xdem_count_offsets) or mx._native_redraw() is None:
        pytest.skip("installed NumPy draws are not supported")
    model.sample(shots, seed=17, bit_packed=True)
    seen = []
    original = mx._sample_byte_counts

    def observe(*args):
        seen.append(original(*args))
        return seen[-1]

    monkeypatch.setattr(mx, "_sample_byte_counts", observe)
    mask = np.zeros(73, bool)
    mask[0] = True
    actual = model.sample(shots, seed=37, bit_packed=True, postselect=mask)
    assert seen == [True]
    with monkeypatch.context() as change:
        change.setattr(mx, "_try_count_offsets", lambda *args: None)
        reference = model.sample(shots, seed=37, bit_packed=True, postselect=mask)
    assert seen == [True, False]
    for a, b in zip(actual[:2], reference[:2], strict=True):
        np.testing.assert_array_equal(a, b)
    assert actual[2] == reference[2]


@pytest.mark.parametrize("bad", [-1, 32])
def test_compact_rejects_out_of_range_singleton_without_targets(bad):
    shots = 32
    table, _ = _table(shots)
    rng = _rng(71)
    state = rng.bit_generator.state["state"]
    words = tuple(v for key in ("state", "inc") for v in (state[key] % 2**64, state[key] >> 64))
    draw = native._xdem_pcg_bytes(shots, table._p, table._rate_index, *words)
    counts = _rng(71).binomial(shots, table._p)
    assert draw is not None and draw.hits == counts.sum()
    line = int(np.flatnonzero(counts == 1)[0])
    hits = np.arange(draw.hits, dtype=np.int64) % shots
    hits[counts[:line].sum()] = bad
    ptr = np.zeros(len(counts) + 1, np.int64)
    idx = np.empty(0, np.int64)
    out = _blank(shots)
    before = rng.bit_generator.state
    with pytest.raises(IndexError, match="shot out of bounds"):
        native._xdem_apply_bytes(rng.bit_generator.capsule, draw, hits, *out, 73, ptr, idx)
    assert rng.bit_generator.state == before and not any(a.any() for a in out)


def _refresh(table, shots):
    assert mx._try_count_offsets(_rng(713), shots, table._p, table) is not None


@pytest.mark.parametrize("shots,tail", [(32, 0), (128, 1), (1024, 2), (32, 3), (7, 63)])
def test_sparse_zero_groups_preserve_numpy(shots, tail):
    table, rates = _table(shots, tail)
    rates[:] = np.resize(np.array([.0001, .003, .0007, .008]) / shots, len(rates))
    rates[::257] = 3 / shots  # Rare, nonzero groups, including counts above one.
    _refresh(table, shots)
    actual, reference = _rng(131), _rng(131)
    out = _blank(shots)
    assert _trial(actual, shots, table, out)
    want, _ = _oracle(reference, shots, table)
    assert actual.bit_generator.state == reference.bit_generator.state
    assert any(a.any() for a in out)
    for a, b in zip(out, want, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("lane", range(4))
def test_zero_group_checks_a_retained_alias_and_both_cutoff_sides(lane):
    shots = 32
    table, rates = _table(shots, 3)
    rates[:] = 1e-12
    _refresh(table, shots)
    rng = _rng(43)
    saved = rng.bit_generator.state
    out = _blank(shots)
    i = 65532 + lane
    rates[i] = .025
    assert not _trial(rng, shots, table, out)
    assert rng.bit_generator.state == saved and not any(a.any() for a in out)
    u = _rng(43).random(len(rates))[i]
    assert 1e-6 < u < 1 - 1e-6
    # The same late lane must refuse to guess at the inversion boundary.
    rates[i] = 1 - u ** (1 / shots)
    _refresh(table, shots)
    assert not _trial(rng, shots, table, out)
    assert rng.bit_generator.state == saved and not any(a.any() for a in out)
    for margin in (-3e-10, 3e-10):
        rates[i] = 1 - (u + margin) ** (1 / shots)
        _refresh(table, shots)
        actual, reference = _rng(43), _rng(43)
        out = _blank(shots)
        assert _trial(actual, shots, table, out)
        want, _ = _oracle(reference, shots, table)
        assert actual.bit_generator.state == reference.bit_generator.state
        for a, b in zip(out, want, strict=True):
            np.testing.assert_array_equal(a, b)


def test_shared_rate_index_across_sparse_dispatch_boundary():
    table, rates = _table(128, 3)
    rates[:] = .04 / 128
    _refresh(table, 128)
    for seed, shots in enumerate((127, 129, 128, 127)):
        actual, reference = _rng(seed), _rng(seed)
        out = _blank(shots)
        assert _trial(actual, shots, table, out)
        want, _ = _oracle(reference, shots, table)
        assert actual.bit_generator.state == reference.bit_generator.state
        for a, b in zip(out, want, strict=True):
            np.testing.assert_array_equal(a, b)
