"""The loops over the lines of an error model that skip lines which did not fire, and what they check on the way."""
import gc
import pathlib
import sys

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

NATIVE = _backend._native()
native_only = pytest.mark.skipif(not hasattr(NATIVE, "_stock_xor_xdem_dense"), reason="native writers unavailable")

SHOTS, ND, NO = 40, 19, 2
FILES = [pathlib.Path(__file__).parent / "testdata" / "xtim" / "xdem" / f"{name}.xdem"
         for name in ("toy2obs", "ccz_toy", "ch_cultivation")]


def _columns(lines, rate, seed):
    """Random hits without repeats in a line, and one to four targets for each line."""
    rng = np.random.default_rng(seed)
    counts = rng.binomial(SHOTS, rate / SHOTS, lines)
    first = np.r_[0, counts.cumsum()].astype(np.int64)
    hits = np.concatenate([np.empty(0, np.int64), *(rng.choice(SHOTS, k, replace=False) for k in counts)]).astype(np.int64)
    targets = [np.sort(rng.choice(ND + NO, k, replace=False)) for k in rng.integers(1, 5, lines)]
    ptr = np.r_[0, np.cumsum([len(t) for t in targets], dtype=np.int64)].astype(np.int64)
    return hits, first, ptr, np.concatenate([np.empty(0, np.int64), *targets]).astype(np.int64)


def _reference(hits, first, ptr, idx):
    out = np.zeros((SHOTS, ND + NO), np.uint8)
    for i in range(len(first) - 1):
        out[np.ix_(hits[first[i]:first[i + 1]], idx[ptr[i]:ptr[i + 1]])] ^= 1
    return out


@native_only
@pytest.mark.parametrize("rate", [0, .01, .3, 1, 5])
@pytest.mark.parametrize("lines", [0, 1, 2, 63, 64, 65, 128, 200, 513, 700])
def test_every_writer_against_a_plain_loop(lines, rate):
    columns = _columns(lines, rate, 100 * lines + int(10 * rate))
    want = _reference(*columns)
    for sparse in (False, True):
        out = np.zeros_like(want)
        assert NATIVE._xor_xdem_dense(out, *columns, sparse)
        np.testing.assert_array_equal(out, want)
        det, obs = np.zeros((SHOTS, 3), np.uint8), np.zeros((SHOTS, 1), np.uint8)
        assert NATIVE._xor_xdem_full(det, obs, ND, NO, *columns, sparse)
        np.testing.assert_array_equal(np.unpackbits(det, axis=1, bitorder="little")[:, :ND], want[:, :ND])
        np.testing.assert_array_equal(np.unpackbits(obs, axis=1, bitorder="little")[:, :NO], want[:, ND:])


@native_only
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("line", [0, 63, 64, 130, 199])
def test_bad_columns_are_declined_before_a_write(sparse, line):
    first = np.arange(201, dtype=np.int64).clip(0, 3)
    ptr = np.arange(201, dtype=np.int64)
    good = np.array([1, 2, 3], np.int64), first, ptr, np.zeros(200, np.int64)
    for field, at, value in ((1, line + 1, -1), (1, line + 1, 2 ** 62), (2, line + 1, -5), (2, line + 1, 2 ** 62),
                             (0, 0, SHOTS), (0, 2, -1), (3, 1, ND + NO), (3, 2, -1)):
        columns = [a.copy() for a in good]
        columns[field][at] = value
        out = np.zeros((SHOTS, ND + NO), np.uint8)
        assert not NATIVE._xor_xdem_dense(out, *columns, sparse)
        assert not out.any()


@native_only
@pytest.mark.parametrize("name", ["xdem_repeats", "_xdem_sparse_repeats", "xdem_short_repeats"])
@pytest.mark.parametrize("lines", [5, 200, 70000])
def test_repeats_check_the_lines_that_they_skip(name, lines):
    repeats = getattr(NATIVE, name)
    # Two repeated lines far apart, one of them last, with single hits between.
    counts = np.zeros(lines, np.int64)
    counts[[1, lines // 2, lines - 1]] = 2, 1, 3
    first = np.r_[0, counts.cumsum()]
    hits = np.array([4, 4, 7, 9, 8, 9], np.int64)
    assert repeats(hits, first, 10).tolist() == [1, lines - 1]
    # A single hit too many at the end, a decrease, and hits that no line owns.
    for at, change in ((lines, 1), (lines // 2, -9), (lines, -1)):
        bad = first.copy()
        bad[at] += change
        with pytest.raises(ValueError):
            repeats(hits, bad, 10)
    singles = np.minimum(np.arange(lines + 1, dtype=np.int64), 7)
    if lines > 7:
        with pytest.raises(ValueError):
            repeats(hits, singles, 10)


@pytest.mark.skipif(not hasattr(NATIVE, "_stock_xdem_same_bindings"), reason="native binding check unavailable")
def test_binding_check_keeps_no_reference():
    class Plain:
        value = 3

    groups = ((Plain, "value", vars(Plain)["value"], "absent", None),)
    held = [d for d in gc.get_referents(Plain) if type(d) is dict and d.get("value") == 3]
    before = sys.getrefcount(held[0])
    for _ in range(1000):
        assert NATIVE._xdem_same_bindings(groups, {})
    after = sys.getrefcount(held[0])    # assert keeps references of its own
    assert after == before


@pytest.mark.parametrize("seed", [0, 5, 2 ** 32, 2 ** 64, 2 ** 130 + 7])
@pytest.mark.parametrize("shots", [3, 1500, 5000])
@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
@pytest.mark.parametrize("lean", [False, True])
def test_int_seed_and_its_seed_sequence_give_the_same_rows(path, lean, shots, seed):
    model = mx.XdemModel.from_file(path, sampler_only=lean)
    for packed in (False, True):
        a = model.sample(shots, seed=seed, bit_packed=packed)
        b = model.sample(shots, seed=np.random.SeedSequence(seed), bit_packed=packed)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def test_a_negative_seed_is_refused():
    with pytest.raises(ValueError):
        mx.read_xdem("error(0.1) D0\n").sample(5000, seed=-1)
