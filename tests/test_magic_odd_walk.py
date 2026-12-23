"""
Tests of the C++ walk of `sdim.magic` at odd q (native/src/magic_odd.cpp).

It has to return the rows of the compiled Python walk byte for byte, with and without a mask. The law
of these rows is checked against statevectors in test_magic_sampler.py and test_magic_postselect.py,
which run the C++ walk where the extension is installed.
"""
from __future__ import annotations

import numpy as np
import pytest

from sdim import _backend, magic
from sdim._magic_sample import odd_walk

from . import _magic_circuits as circuits
from .test_magic_model import noisy, noisy_memory
from .test_magic_sampler_options import noisy_protocol, spp_circuit

ODD = (3, 5, 7, 65537, 2147483629)
SIZES = (100, 700, 256, 1, 4096, 37, 0, 1500)

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs sdim._native")


def pair(model, **options) -> tuple:
    """Two samplers of one seed: with the C++ walk, and with the compiled Python walk."""
    new, old = [magic.MagicSampler(model, seed=29, **options) for _ in range(2)]
    assert new._odd_walk() is not None
    old._odd = False
    return new, old


def assert_same(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b


def masks(sampler):
    """All detectors, those no axis touches, those an axis touches, one of them, and every second one."""
    every = np.arange(sampler.num_detectors)
    touched = np.intersect1d(every, sampler._arrays.axes[12])
    found = [every, np.setdiff1d(every, touched), touched, every[-1:], every[::2]]
    return [m for m in found if len(m)]


def check(model, dtype="auto", sizes=SIZES):
    """Compares calls of several sizes, with and without a mask, one after another on the same streams."""
    new, old = pair(model, dtype=dtype)
    for shots in sizes:
        assert_same(new.sample(shots), old.sample(shots))
    for mask in masks(new):
        for shots in sizes:
            assert_same(new.sample(shots, postselect=mask), old.sample(shots, postselect=mask))
    return new


@pytest.mark.parametrize("dtype", ["auto", np.int64])
@pytest.mark.parametrize("d", ODD)
def test_the_rows_are_those_of_the_python_walk(d, dtype):
    for model in (magic.model(noisy_memory(d, 5, 4)), magic.model(noisy_protocol(d)),
                  magic.model(noisy_memory(d, 3, 3), merge=False)):
        assert not check(model, dtype)._axis_free


@pytest.mark.parametrize("d", (3, 5, 7))
def test_channels_that_are_not_uniform(d):
    """Table mechanisms, several of them on axes."""
    rng = np.random.default_rng(3)
    model = magic.model(noisy(circuits.magic_protocol(d), rng, kinds=("t1", "t2"))[0])
    assert (model.table_index >= 0).any()
    check(model)


@pytest.mark.parametrize("d", (3, 7, 2147483629))
def test_models_without_live_axes(d):
    for circuit in (spp_circuit(d), noisy_memory(d, 4, 3, magic_layer=False)):
        assert check(magic.model(circuit))._axis_free


@pytest.mark.parametrize("d", (3, 65537))
def test_mechanisms_that_always_fire(d):
    """Fully mixing channels, whose mechanisms are drawn outside the bins, and one that is nearly so."""
    circuit = noisy_memory(d, 3, 3)
    noise = [op for op in circuit.operations if op.name in ("N1", "N2")]
    for op, part in ((noise[0], 1.0), (noise[len(noise) // 2], 1.0), (noise[3], 0.97)):
        op.params["prob"] = part * (1 - d ** (-2 if op.name == "N1" else -4))
    model = magic.model(circuit, merge=False)
    assert len(check(model)._arrays.bins[5])


@pytest.mark.parametrize("threads", (1, 3))
def test_threads(threads):
    model = magic.model(noisy_memory(5, 5, 4))
    new, old = pair(model)
    for options in ({}, {"postselect": np.arange(new.num_detectors)}):
        assert_same(new.sample(70_000, threads=threads, **options), old.sample(70_000, **options))


def test_the_other_options_go_on_from_the_same_place():
    """The fired lists come from the Python walk, so calls with and without them have to share one stream."""
    new, old = pair(magic.model(noisy_memory(3, 4, 4)))
    for shots in (300, 1000):
        assert_same(new.sample(shots), old.sample(shots))
        det, obs, fired = new.sample(shots, return_fired=True)
        want = old.sample(shots, return_fired=True)
        assert_same((det, obs), want[:2])
        assert fired.num_shots == want[2].num_shots
    assert_same(new.sample(500), old.sample(500))


def test_arrays_that_do_not_fit_are_refused():
    sampler = magic.MagicSampler(magic.model(noisy_memory(3, 3, 2)), seed=1)
    walk, nd, no = sampler._odd_walk(), sampler.num_detectors, sampler.num_observables
    states = sampler._stream.states(0, 2)
    det, obs = np.zeros((512, nd), dtype=np.uint8), np.zeros((512, no), dtype=np.uint8)
    assert walk.rows(states, 0, 2, det, obs)
    assert not walk.rows(states, 0, 2, det[:511], obs)
    assert not walk.rows(states, 0, 2, det, obs.astype(np.int64))
    assert not walk.rows(states, 0, 2, det.astype(np.float64), obs.astype(np.float64))
    assert not walk.rows(states, 0, 2, det[:, 1:].copy(), obs)
    with pytest.raises(ValueError, match="states"):
        walk.rows(states, 0, 3, det, obs)
    with pytest.raises(ValueError, match="mask"):
        walk.kept(states, 0, 2, np.zeros(nd + 1, dtype=np.uint8), nd, 8)
    big = magic.MagicSampler(magic.model(noisy_memory(65537, 3, 2)), seed=1)
    assert not big._odd_walk().rows(states, 0, 2, np.zeros((512, big.num_detectors), dtype=np.uint16),
                                    np.zeros((512, big.num_observables), dtype=np.uint16))


def test_arrays_of_another_model_are_refused():
    """The constructor checks every index that the walk uses."""
    sampler = magic.MagicSampler(magic.model(noisy_memory(3, 3, 2)), seed=1)
    a, nd = sampler._arrays, sampler.num_detectors
    assert odd_walk(a, nd) is not None

    def changed(name, i, value):
        part = list(getattr(a, name))
        part[i] = value(part[i])
        return a._replace(**{name: tuple(part)})

    def first(value):
        def change(x):
            x = np.array(x)
            x[0] = value
            return x
        return change

    broken = [
        changed("axes", 3, lambda x: x[:-1]), changed("axes", 3, first(10 ** 9)), changed("axes", 4, first(-1)),
        changed("axes", 12, first(10 ** 6)), changed("axes", 15, first(-1)), changed("axes", 0, lambda n: nd - 1),
        changed("axes", 13, first(3)), changed("walk", 0, lambda x: x[:-1]), changed("walk", 0, first(10 ** 6)),
        changed("walk", 3, lambda x: x + np.uint64(1)), changed("bins", 0, first(1)), changed("bins", 2, first(1.0)),
    ]
    for arrays in broken:
        with pytest.raises(ValueError, match="do not fit together"):
            odd_walk(arrays, nd)
