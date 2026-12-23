"""
Small calls of `sdim.magic.MagicSampler`: threads that the C++ walk starts itself, and the last block drawn with the others.

No row may depend on either. Every test compares with the rows of one thread and whole blocks.
"""

import threading

import numpy as np
import pytest

from sdim import _backend, _magic_sample, magic

from .test_magic_blocks import MODELS, cultivation
from .test_magic_sampler_options import PythonWalk, noisy_protocol

native = _backend._native()


@pytest.fixture(scope="module", params=["four words", "cultivation_d5", "distillation", "no axes", "q = 3"])
def model(request):
    if request.param == "distillation":  # no observables
        return magic.model(cultivation("distillation_15_1_3_gatenoise"))
    return magic.model(noisy_protocol(3)) if request.param == "q = 3" else MODELS[request.param]()


def whole(model, seed, shots, dtype=np.int64):
    """The first `shots` rows of a seed: blocks of 256 shots, one call each, on one thread, without the extension."""
    sampler = PythonWalk(model, seed=seed, dtype=dtype)
    parts = [sampler.sample(256, threads=1) for _ in range(-(-shots // 256))]
    return tuple(np.concatenate([p[k] for p in parts])[:shots] for k in (0, 1))


@pytest.fixture(params=["as it is", "always a team", "never a team"])
def team(request, monkeypatch):
    if request.param != "as it is":
        monkeypatch.setattr(_magic_sample, "_TEAM_NS", (0.0, 1e30) if "always" in request.param else (1e30, 1e30))
        monkeypatch.setattr(_magic_sample, "thread_count", lambda: 4)
    return request.param


@pytest.mark.parametrize("dtype", [np.int64, "auto"])
@pytest.mark.parametrize("lanes", [False, True])
def test_rows_do_not_depend_on_the_calls(model, team, lanes, dtype, monkeypatch):
    monkeypatch.setattr(magic, "_LANE_SHOTS", 0 if lanes else 1 << 40)
    want = whole(model, 5, 40_000, dtype)
    assert want[0].any() and not want[0].all()
    rng = np.random.default_rng(3)
    for trial in range(2):
        sampler, at = magic.MagicSampler(model, seed=5, dtype=dtype), 0
        while at < 30_000:
            n = int(rng.choice([1, 24, 232, 255, 256, 257, 511, 512, 513, 1000, 1024, 2048, 5000]))
            threads = [None, 1, 2, 7][int(rng.integers(4))]
            det, obs = sampler.sample(n, threads=threads)
            assert det.dtype == want[0].dtype and det.shape == (n, want[0].shape[1])
            assert np.array_equal(det, want[0][at:at + n]) and np.array_equal(obs, want[1][at:at + n]), (trial, at, n)
            assert det.flags.c_contiguous and det.flags.writeable and det.flags.aligned
            det[...], obs[...] = 1, 1  # the caller's own arrays
            at += n


def test_rows_do_not_depend_on_what_the_calls_return(model, team):
    want = whole(model, 8, 30_000)
    mask = np.arange(0, want[0].shape[1], 3)
    rng = np.random.default_rng(4)
    sampler, at = magic.MagicSampler(model, seed=8), 0
    while at < 25_000:
        n, kind = int(rng.choice([3, 255, 300, 1000, 1024, 2000])), int(rng.integers(4))
        det, obs = want[0][at:at + n], want[1][at:at + n]
        if kind == 0:
            got = sampler.sample(n)
        elif kind == 1:
            got = sampler.sample(n, return_fired=True)
        elif kind == 2:
            got = sampler.sample(n, postselect=mask)
            keep = ~det[:, mask].any(1)
            det, obs = det[keep], obs[keep]
        elif model.dimension == 2:
            got = sampler.sample(n, bit_packed=True)
            det, obs = (np.packbits(x != 0, axis=1, bitorder="little") for x in (det, obs))
        else:
            got = sampler.sample(n, threads=2)
        assert np.array_equal(got[0], det) and np.array_equal(got[1], obs), (at, n, kind)
        at += n


def test_a_sampler_shared_by_threads_gives_each_row_once(model, team):
    want = whole(model, 9, 24 * 700)
    sampler, parts = magic.MagicSampler(model, seed=9), []

    def work():
        for _ in range(4):
            parts.append(sampler.sample(700)[0])
    workers = [threading.Thread(target=work) for _ in range(6)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    # A call takes a run of consecutive shots.
    left = {i: want[0][700 * i:700 * (i + 1)].tobytes() for i in range(24)}
    for part in parts:
        left.pop(next(i for i, rows in left.items() if rows == part.tobytes()))
    assert not left


@pytest.mark.skipif(native is None, reason="needs the C++ extension")
def test_a_call_with_a_partial_block_draws_it_with_the_others(monkeypatch):
    made = MODELS["cultivation_d5"]()
    calls = []

    class Counted:
        def __getattr__(self, name):
            return getattr(native, name)

        def magic_walk(self, *args):
            calls.append((args[2] - args[1], args[15] if len(args) > 15 else 1))
            return native.magic_walk(*args)
    monkeypatch.setattr("sdim.dem._native_walk", lambda: Counted())
    monkeypatch.setattr(_magic_sample, "_TEAM_NS", (0.0, 1e30))
    sampler = magic.MagicSampler(made, seed=1)
    sampler.sample(1000, threads=3)
    assert calls == [(4, 3)]
    sampler.sample(1000, threads=3)  # 24 shots of the last block first
    assert calls[1:] == [(4, 3)]
    sampler.sample(200, threads=3)
    assert calls[2:] == [(1, 1)]


@pytest.mark.skipif(native is None, reason="needs the C++ extension")
@pytest.mark.parametrize("dtype", [np.uint8, np.int64])
@pytest.mark.parametrize("isa", [i for i in ("scalar", "avx2", "avx512") if i in _backend.native_supported_isas()])
@pytest.mark.parametrize("name", ["cultivation_d5", "distillation"])
def test_the_rows_of_one_call_of_the_extension(name, isa, dtype, monkeypatch):
    monkeypatch.setattr(magic, "_LANE_SHOTS", 0)
    monkeypatch.setenv("SDIM_NATIVE_ISA", "avx512")
    made = MODELS[name]() if name in MODELS else magic.model(cultivation("distillation_15_1_3_gatenoise"))
    sampler = magic.MagicSampler(made, seed=6, dtype=dtype)
    plan, nd = sampler._lane_plan(1 << 30), sampler.num_detectors
    if plan is None:
        pytest.skip("no plan on this machine")
    want = whole(made, 6, 40 * 256, dtype)
    item, states = np.dtype(dtype).itemsize, sampler._stream.states(0, 40)
    for threads in (1, 3):
        at, rest, block = 0, None, 0
        for shots in (1, 254, 2, 255, 256, 300, 212, 512, 1000, 1024, 24, 5000, 1):
            used = at % 256
            det, obs, more = native.magic_lane_call(plan, states[block:], shots, rest, used, nd, item, isa, threads)
            assert det.dtype == dtype and np.array_equal(det[:shots], want[0][at:at + shots])
            assert (obs is None) == (sampler.num_observables == 0)
            assert obs is None or np.array_equal(obs[:shots], want[1][at:at + shots])
            new = max(0, -(-(at + shots) // 256) - block)
            at, block = at + shots, block + new
            assert (more is not None) == (new > 0 and at % 256 > 0)
            if new:
                rest = more
            elif at % 256 == 0:
                rest = None
            if more is not None:
                assert np.array_equal(more[0], want[0][256 * (block - 1):256 * block])


@pytest.mark.skipif(native is None, reason="needs the C++ extension")
def test_one_call_of_the_extension_refuses_wrong_sizes(monkeypatch):
    monkeypatch.setattr(magic, "_LANE_SHOTS", 0)
    sampler = magic.MagicSampler(MODELS["cultivation_d5"](), seed=6, dtype=np.uint8)
    plan, nd = sampler._lane_plan(1 << 30), sampler.num_detectors
    if plan is None:
        pytest.skip("no plan on this machine")
    states, no = sampler._stream.states(0, 4), sampler.num_observables
    good = dict(states=states, shots=1024, rest=None, used=0, nd=nd, item=1, isa="scalar", threads=1)
    native.magic_lane_call(plan, **good)
    short = np.zeros((9, nd), np.uint8), np.zeros((9, no), np.uint8)
    for wrong in (dict(shots=0), dict(shots=1025), dict(states=states[:, :3].copy()), dict(used=257), dict(used=-1),
                  dict(nd=0), dict(nd=nd + no + 1), dict(item=2), dict(rest=short, used=8)):
        with pytest.raises(ValueError):
            native.magic_lane_call(plan, **{**good, **wrong})
