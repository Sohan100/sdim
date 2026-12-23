"""
The native batches of `XdemModel.sample` against the numba path, which has to give the same bytes.
"""

from __future__ import annotations

import copy
import pathlib
import pickle
import random

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

FILES = sorted((pathlib.Path(__file__).parent / "testdata" / "xtim" / "xdem").glob("*.xdem"))
pytestmark = pytest.mark.skipif(not hasattr(_backend._native(), "XdemShots"), reason="needs sdim._native with XdemShots")


def _both(model, monkeypatch, shots, **options):
    """The rows of the native path, equal to those of the numba path in value, shape and dtype."""
    used = []
    native = mx.XdemModel._native_shots

    def spy(self, *args):
        used.append(native(self, *args))
        return used[-1]

    with monkeypatch.context() as patch:
        patch.setattr(mx.XdemModel, "_native_shots", spy)
        rows = model.sample(shots, **options)
        patch.setattr(mx.XdemModel, "_native_shots", lambda *args: None)
        expected = model.sample(shots, **options)
    assert used and used[0] is not None, "the native path declined"
    for a, b in zip(rows[:2], expected[:2]):
        assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
    assert rows[2:] == expected[2:]
    return rows


def _model(rng, nd, no, axes, gauges, lines, p) -> mx.XdemModel:
    n = nd + no

    def some(size, most):
        return frozenset(rng.sample(range(size), rng.randint(0, min(size, most))))

    def turns(most):
        return {a: rng.choice((1, -1)) for a in some(axes, most)}

    made = [mx.XdemAxis(rng.randrange(2), some(n, 5), some(gauges, 4), frozenset()) for _ in range(axes)]
    rows = []
    for _ in range(lines):
        plain = rng.random() < 0.3
        rows.append(mx.XdemLine(p * rng.random(), some(n, 4), frozenset() if plain else some(axes, 3),
                                {} if plain else turns(6), {} if plain else turns(2)))
    return mx.XdemModel(nd, no, gauges, 0, lines, made, rows, True)


@pytest.mark.parametrize("path", [p for p in FILES if "\naxis " in p.read_text()], ids=lambda p: p.stem)
def test_the_files_give_the_rows_of_the_numba_path(path, monkeypatch):
    for only in (False, True):
        model = mx.XdemModel.from_file(path, sampler_only=only)
        for shots in (2, 255, 257, 30_000):
            for packed in (False, True):
                _both(model, monkeypatch, shots, seed=shots, bit_packed=packed)


@pytest.mark.parametrize("nd, no, axes, gauges", [
    (1, 0, 1, 1), (0, 3, 5, 2), (5, 2, 12, 6), (8, 8, 64, 20), (63, 1, 65, 64), (60, 5, 30, 12), (64, 64, 128, 64),
    (107, 1, 72, 16), (100, 29, 129, 33), (3, 200, 40, 40), (255, 1, 256, 64), (0, 0, 3, 2)])
def test_random_models_give_the_rows_of_the_numba_path(nd, no, axes, gauges, monkeypatch):
    rng = random.Random(1000 * nd + axes)
    for case in range(6):
        model = _model(rng, nd, no, axes, gauges, 40, (0.02, 0.2, 1.0)[case % 3])
        model.lines[0] = mx.XdemLine(0.5, frozenset(), rot={0: 1})   # at least one line turns an axis
        for isa in [x for x in _backend.native_supported_isas() if x in ("scalar", "avx2", "neon")]:
            monkeypatch.setattr(mx, "native_isa", lambda isa=isa: isa)
            for packed in (False, True):
                _both(model, monkeypatch, 1500, seed=case, bit_packed=packed)


def test_threads_and_postselection(monkeypatch):
    model = mx.XdemModel.from_file(next(p for p in FILES if p.stem == "cultivation_d5"))
    alone = _both(model, monkeypatch, 20_001, seed=4)
    for threads in (1, 2, 5, 400):
        for a, b in zip(alone, _both(model, monkeypatch, 20_001, seed=4, threads=threads)):
            assert np.array_equal(a, b)
    kept = _both(model, monkeypatch, 20_001, seed=4, postselect=range(40))
    assert 0 < kept[2]["passed"] == len(kept[0]) < 20_001 and not kept[0][:, :40].any()


def test_an_edit_of_the_lines_or_axes_shows(monkeypatch):
    model = _model(random.Random(3), 12, 2, 10, 5, 30, 0.3)
    before = _both(model, monkeypatch, 3000, seed=1)
    model.lines[2] = mx.XdemLine(0.9, frozenset({3}), rot={1: 1})
    second = _both(model, monkeypatch, 3000, seed=1)
    assert not np.array_equal(before[0], second[0])
    # The same probabilities and rotations with another target.
    model.lines[2].targets = frozenset({4})
    third = _both(model, monkeypatch, 3000, seed=1)
    assert not np.array_equal(second[0], third[0])
    model.axes[1] = mx.XdemAxis(1, frozenset({0, 5}), frozenset({1}), frozenset())
    assert not np.array_equal(third[0], _both(model, monkeypatch, 3000, seed=1)[0])


def test_an_edited_size_below_the_bits_in_use_takes_the_numba_path(monkeypatch):
    model = _model(random.Random(4), 12, 2, 10, 5, 30, 0.3)
    model.axes[0].img = frozenset({14})
    with monkeypatch.context() as patch:
        patch.setattr(mx.XdemModel, "_native_shots", lambda *args: None)
        expected = model.sample(1000, seed=2)
    for a, b in zip(model.sample(1000, seed=2), expected):
        assert np.array_equal(a, b)


def test_a_model_that_drew_shots_can_be_copied():
    model = mx.XdemModel.from_file(next(p for p in FILES if p.stem == "rm15rep"))
    rows = model.sample(5000, seed=1)
    for other in (copy.copy(model), copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        for a, b in zip(rows, other.sample(5000, seed=1)):
            assert np.array_equal(a, b)


def test_an_extension_without_the_class_gives_the_same_rows(monkeypatch):
    """A big-endian build has no XdemShots, and its shots come from the numba path."""
    model = mx.XdemModel.from_file(next(p for p in FILES if p.stem == "rm15rep"))
    rows = [model.sample(5000, seed=1, bit_packed=packed) for packed in (False, True)]
    monkeypatch.delattr(_backend._native(), "XdemShots")
    fresh = mx.XdemModel.from_file(next(p for p in FILES if p.stem == "rm15rep"))
    for packed in (False, True):
        for a, b in zip(rows[packed], fresh.sample(5000, seed=1, bit_packed=packed)):
            assert a.dtype == b.dtype and np.array_equal(a, b)


def test_the_rows_follow_the_exact_law():
    """Shots of a file with interacting lines against `exact_law`, by a chi-square of all outcomes."""
    model = _model(random.Random(8), 3, 1, 4, 3, 7, 0.9)
    law = model.exact_law()
    shots = 400_000
    det, obs = model.sample(shots, seed=12)
    seen = {}
    values, counts = np.unique(np.concatenate([det, obs], axis=1), axis=0, return_counts=True)
    for value, count in zip(values.tolist(), counts.tolist()):
        seen[tuple(value)] = count
    expected = {tuple((key >> j) & 1 for j in range(4)): p * shots for key, p in law.items() if p}
    assert set(seen) <= set(expected)
    chi = sum((seen.get(k, 0) - e) ** 2 / e for k, e in expected.items())
    free = len(expected) - 1
    assert chi < free + 6 * (2 * max(free, 1)) ** 0.5


def test_the_redraw_is_that_of_numpy():
    """`Generator.choice` without replacement: the same picks, and the generator stops at the same number."""
    redraw = mx._native_redraw()
    if redraw is None:
        pytest.skip("this NumPy draws without replacement in another way")
    rng = random.Random(0)
    for case in range(400):
        shots = rng.choice((1, 2, 5, 50, 300, 9999, 10_000, 10_001, 20_000, 100_000))
        sizes = [rng.randint(0, min(shots, 3000)) for _ in range(3)]
        first = np.r_[0, np.cumsum(sizes)].astype(np.int64)
        ours, theirs = np.random.default_rng(case), np.random.default_rng(case)
        if case % 2:   # half of a 64-bit number waits in the generator
            ours.integers(0, 5, dtype=np.uint32), theirs.integers(0, 5, dtype=np.uint32)
        out = np.full(first[-1], -1, dtype=np.int64)
        redraw(ours.bit_generator.capsule, out, first, np.array([0, 2], dtype=np.int64), shots)
        for i in (0, 2):
            assert np.array_equal(out[first[i]:first[i + 1]], theirs.choice(shots, size=sizes[i], replace=False))
        assert (out[first[1]:first[2]] == -1).all()
        assert ours.bit_generator.state == theirs.bit_generator.state


def test_bad_arrays_raise():
    module = _backend._native()
    model = mx.XdemModel.from_file(FILES[0])
    tables = model._kernel_tables()
    n = sum(model._readout_sizes())
    shots = module.XdemShots(*tables, n)
    lines = model.num_lines
    pool = np.random.SeedSequence(1, spawn_key=(1,)).pool
    out = np.zeros((300, n), dtype=np.uint8)
    none, first = np.zeros(0, dtype=np.int64), np.zeros(lines + 1, dtype=np.int64)
    shots.draw(none, first, 0, 300, pool, 0, out, None, "scalar")
    for args in ((none, first[:-1], 0, 300), (none, first + 1, 0, 300), (none, first, 1, 300), (none, first, 0, 301),
                 (np.zeros(1, dtype=np.int64), first, 0, 300)):
        with pytest.raises(ValueError):
            shots.draw(*args, pool, 0, out, None, "scalar")
    with pytest.raises(ValueError):
        module.XdemShots(*tables, 257)
