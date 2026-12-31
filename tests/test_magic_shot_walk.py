"""
Tests of the C++ walk of `sdim.magic` for models of any size (native/src/magic_shots.cpp).

It has to return the rows of the compiled Python walk byte for byte, with and without a mask. The law
of these rows is checked against statevectors in test_magic_sampler.py and test_magic_postselect.py,
which run the C++ walk where the extension is installed.
"""
from __future__ import annotations

import os
import signal
import tempfile

import numpy as np
import pytest
from scipy import stats

import sdim
from sdim import _backend, magic
from sdim._magic_sample import shot_walk
from sdim.dem import _native_walk_plan

from . import _magic_circuits as circuits
from ._jit_mode import sized
from .test_magic_blocks import MODELS
from .test_magic_model import noisy, noisy_memory
from .test_magic_sampler import noisy_law
from .test_magic_sampler_options import noisy_protocol, spp_circuit

ODD = (3, 5, 7, 65537, 2147483629)
SIZES = (100, 700, 256, 1, 4096, 37, 0, 1500)

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs sdim._native")


def pair(model, **options) -> tuple:
    """Two samplers of one seed: with the C++ walk, and with the compiled Python walk."""
    new, old = [magic.MagicSampler(model, seed=29, **options) for _ in range(2)]
    assert new._shot_walk() is not None
    old._shots = False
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


@pytest.mark.parametrize("q", [2, 3])
def test_draws_at_a_block_boundary(q):
    model = magic.MagicDetectorErrorModel.from_text(
        f"DIMENSION {q}\nDETECTORS 2\nOBSERVABLES 1\nAXES 1\nGAUGE 1\n"
        "AXIS A0 T 0 D0=1 L0=1 | K0=1\nERROR(0.6) D1=1 A0=1\n")
    for shots in (1, 257, 769):
        got = model.sample(shots, seed=7)
        with _backend._without_native():
            assert_same(got, model.sample(shots, seed=7))
    if q == 3:
        check(model, dtype=np.int64, sizes=(1, 257))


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
    walk, nd, no = sampler._shot_walk(), sampler.num_detectors, sampler.num_observables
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
    assert not big._shot_walk().rows(states, 0, 2, np.zeros((512, big.num_detectors), dtype=np.uint16),
                                    np.zeros((512, big.num_observables), dtype=np.uint16))


def test_arrays_of_another_model_are_refused():
    """The constructor checks every index that the walk uses."""
    sampler = magic.MagicSampler(magic.model(noisy_memory(3, 3, 2)), seed=1)
    a, nd = sampler._arrays, sampler.num_detectors
    assert shot_walk(a, nd) is not None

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
            shot_walk(arrays, nd)


def ring(qubits: int, steps: tuple, extra: int = 0, p: float = 0.02, table: bool = False) -> sdim.Circuit:
    """
    A circuit at q = 2 with T on Z_i and on Z_i Z_(i+s) for each s in steps, X noise, and the inverse gates.

    It has one gauge column for each of the qubits, 2 (1 + len(steps)) chain positions for each of them, and a
    detector for each of them and for each of the `extra` qubits, which have noise and no T gate. With `table` the
    first qubit has a general channel.
    """
    c = sdim.Circuit(qubits + extra, 2)
    ring_ = list(range(qubits))
    pairs = [(i, (i + s) % qubits) for s in steps for i in ring_]
    c.add_gate("H", ring_)
    c.add_gate("T", ring_)
    for i, j in pairs:
        c.add_gate("CNOT", i, j)
        c.add_gate("T", j)
        c.add_gate("CNOT_INV", i, j)
    if table:
        c.add_gate("N1", [0], pauli_probs={(1, 0): 0.6 * p, (0, 1): 0.1 * p, (1, 1): 0.3 * p})
    c.add_gate("N1", list(range(int(table), qubits + extra)), noise_channel="f", prob=p)
    for i, j in reversed(pairs):
        c.add_gate("CNOT", i, j)
        c.add_gate("T_INV", j)
        c.add_gate("CNOT_INV", i, j)
    c.add_gate("T_INV", ring_)
    c.add_gate("H_INV", ring_)
    c.add_gate("M", list(range(qubits + extra)))
    for i in range(qubits + extra - 1):
        c.add_gate("DETECTOR", expr=f"rec[-{qubits + extra - i}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def size(sampler) -> tuple:
    """(detectors and observables, gauge columns, chain positions)."""
    axes = sampler._arrays.axes
    return axes[0], axes[17], len(axes[3])


@pytest.mark.parametrize("p", (0.002, 0.05, 0.4))
@pytest.mark.parametrize("circuit, want", [
    ((20, (1,), 107), (127, 20, 80)), ((20, (1,), 108), (128, 20, 80)), ((20, (1,), 109), (129, 20, 80)),
    ((63, ()), (63, 63, 126)), ((64, ()), (64, 64, 128)), ((65, ()), (65, 65, 130)),
    ((31, (1, 2, 3)), (31, 31, 248)), ((32, (1, 2, 3)), (32, 32, 256)), ((33, (1, 2, 3)), (33, 33, 264)),
    ((90, (1, 2)), (90, 90, 540)), ((150, (1,), 60), (210, 150, 600)),
])
def test_qubit_models_on_both_sides_of_each_limit(circuit, want, p):
    """The walk of small models takes 128 targets, 64 gauge columns and 256 positions. This one takes the others."""
    model = magic.model(ring(*circuit, p=p))
    new, old = [magic.MagicSampler(model, seed=29, dtype="auto") for _ in range(2)]
    assert size(new) == want
    large = want[0] > 128 or want[1] > 64 or want[2] > 256
    assert (new._shot_walk() is not None) == large
    with _backend._without_native():
        assert old._shot_walk() is None
        sizes = (700, sized(3000, 900))
        rows = [old.sample(n) for n in sizes]
        kept = [old.sample(sizes[1], postselect=mask) for mask in masks(old)]
    for got, wanted in zip([new.sample(n) for n in sizes], rows):
        assert_same(got, wanted)
    for mask, wanted in zip(masks(new), kept):
        assert_same(new.sample(sizes[1], postselect=mask, threads=2), wanted)


@pytest.mark.parametrize("p", (0.01, 0.4))
@pytest.mark.parametrize("circuit", [(4, (1,)), (20, (1, 2)), (70, (1,), 80)])
def test_qubit_models_with_general_channels(circuit, p):
    model = magic.model(ring(*circuit, p=p, table=True))
    assert (model.table_index >= 0).any()
    check(model, np.int64, sized(SIZES, (100, 700, 256, 1, 37, 0, 500)))


def test_qubit_memories():
    for circuit in (noisy_memory(2, 12, 12), noisy_memory(2, 9, 17)):
        assert size(check(magic.model(circuit)))[0] > 128


def test_threads_share_the_stored_rotations():
    """The first threads that need the rotation of a fault make it at the same time."""
    model = magic.model(ring(80, (1, 2), 0, 0.01))
    want = magic.MagicSampler(model, seed=3).sample(60_000, threads=1)
    for _ in range(3):
        assert_same(magic.MagicSampler(model, seed=3).sample(60_000, threads=4), want)


@pytest.mark.parametrize("table", (False, True))
def test_law_of_a_qubit_model_is_that_of_the_state_vector(table):
    """The small circuits of this test take the C++ walk of the small models without a table, so it is called here."""
    circuit = ring(5, (1, 2), 0, 0.3, table)
    law, model = noisy_law(circuit), magic.model(circuit)
    sampler = magic.MagicSampler(model, seed=17)
    sampler._shots = shot_walk(sampler._arrays, sampler.num_detectors)
    n = 200_000
    values = (np.concatenate(sampler.sample(n), axis=1) + model.analysis.reference) % 2
    counts = np.bincount(np.ravel_multi_index(tuple(values.T), law.shape), minlength=law.size)
    expected = law.reshape(-1) * n
    assert not counts[expected < 1e-6].any()
    big = expected >= 5
    p_value = stats.chisquare(counts[big], expected[big] * counts[big].sum() / expected[big].sum()).pvalue
    assert p_value > 1e-4


def checked_qubit(rounds: int, p: float):
    """A qubit in |+> with T, T_INV on its parity with a flag that a fault can set, and a check of X, each round."""
    c = sdim.Circuit(4, 2)
    flag, qubit, parity, check_qubit = range(4)
    c.add_gate("H", qubit)
    for _ in range(rounds):
        c.add_gate("N1", flag, prob=p, noise_channel="f")
        c.add_gate("T", qubit)
        c.add_gates("CNOT", [qubit, flag], [parity, parity])
        c.add_gate("T_INV", parity)
        c.add_gates("CNOT", [flag, qubit], [parity, parity])
        c.add_gate("H", check_qubit)
        c.add_gate("CNOT", check_qubit, qubit)
        c.add_gate("M_X", check_qubit)
        c.add_gate("DETECTOR", expr="rec[-1]")
        c.add_gate("RESET", check_qubit)
    c.add_gate("M_X", qubit)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("rounds, p", ((70, 0.03), (90, 0.004)))
def test_the_rows_stay_when_a_rotation_is_stored(rounds, p):
    """A rotation is stored after some shots with it. The rows before, at and after that shot are the same."""
    model = magic.model(checked_qubit(rounds, p))
    check(model, sizes=(1, 255, 256, 2000, 300, 10000))
    for sizes in ((256,) * 12, (12000,)):
        new, old = pair(model)
        for shots in sizes:
            mask = masks(new)[2]
            assert_same(new.sample(shots, postselect=mask), old.sample(shots, postselect=mask))
        assert_same(new.sample(3000, threads=4), old.sample(3000, threads=1))


def table_model():
    c = sdim.Circuit(1, 2)
    for name, options in (("H", {}), ("T", {}), ("N1", {"pauli_probs": {(1, 0): 0.2, (0, 1): 0.2}}), ("T_INV", {}),
                          ("M_X", {})):
        c.add_gate(name, 0, **options)
    c.add_gate("DETECTOR", expr="rec[-1]")
    return magic.model(c)


@pytest.mark.parametrize("threshold", (1, 2 ** 32, -1))
def test_a_wrong_threshold_of_a_table_is_refused(threshold):
    """A threshold of 2**32 would reject every draw."""
    arrays = table_model().compile_sampler(1)._arrays
    assert shot_walk(arrays, 1) is not None
    walk = list(arrays.walk)
    walk[4] = walk[4].copy()
    walk[4][:, 4] = threshold
    with pytest.raises(ValueError, match="do not fit together"):
        shot_walk(arrays._replace(walk=tuple(walk)), 1)


def test_logarithms_that_are_not_finite_are_refused(monkeypatch):
    from sdim import dem_fast
    arrays = table_model().compile_sampler(1)._arrays
    for name in ("_LN_C", "_INV_C"):
        bad = getattr(dem_fast, name).copy()
        bad[7] = np.nan
        with monkeypatch.context() as patch:
            patch.setattr(dem_fast, name, bad)
            with pytest.raises(ValueError, match="do not fit together"):
                shot_walk(arrays, 1)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_model_without_memory_does_not_crash():
    """
    `model` with one failed allocation after another raises or finishes.

    nanobind ends the process when it has no memory for the arguments of a call. No other abort passes.
    """
    memory = pytest.importorskip("_testcapi")
    circuit = checked_qubit(2, 0.01)
    magic.model(circuit)
    known = b"Critical nanobind error: scoped_pymalloc(): could not allocate"
    crashed = []
    for k in range(1, 300):
        said = tempfile.TemporaryFile()
        child = os.fork()
        if not child:
            os.dup2(said.fileno(), 2)
            try:
                spare = [{} for _ in range(200)] + [[] for _ in range(200)]  # so that a new dict or list allocates
                memory.set_nomemory(k, k + 1)
                magic.model(circuit)
            except BaseException:
                pass
            finally:
                memory.remove_mem_hooks()
                del spare
                os._exit(0)
        status = os.waitpid(child, 0)[1]
        said.seek(0)
        clean = os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        known_abort = os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGABRT and known in said.read()
        if not clean and not known_abort:
            crashed.append((k, status))
        said.close()
    assert not crashed


@pytest.mark.parametrize("dtype", ["auto", np.int64])
def test_masked_shots_of_a_large_model_without_axes(dtype):
    """140 detectors, more than the plan for small models takes."""
    c = sdim.Circuit(141, 2)
    for i in range(141):
        c.add_gate("N1", i, prob=0.004, noise_channel="d")
    for i in range(140):
        c.add_gate("CNOT", i, i + 1)
    for i in range(141):
        c.add_gate("M", i)
    for i in range(140):
        c.add_gate("DETECTOR", expr=f"rec[{i - 141}] + rec[{i - 140}]" if i % 3 else f"rec[{i - 141}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    model = magic.model(c)
    new, old = [magic.MagicSampler(model, seed=8, dtype=dtype) for _ in range(2)]
    old._free_shots = False
    for mask in (np.arange(140), np.array([3, 77]), np.arange(0, 140, 7)):
        for shots in (100, 700, 5000, 300, 20000):
            got, want = new.sample(shots, postselect=mask), old.sample(shots, postselect=mask)
            assert_same(got, want)
            assert 0 < got[2] or shots < 5000
        assert_same(new.sample(900), old.sample(900))
        assert_same(new.sample(9000, postselect=mask, threads=3), old.sample(9000, postselect=mask, threads=1))
    assert new._axis_free and new._free_shots and new._kept[1] is None


def assert_kept(arrays, nd: int, no: int, blocks: int = 24):
    """
    `kept` of a walk against its rows, for several masks.

    The first call with a mask makes the row of each shot. Later ones know most rejected shots without it.
    """
    walk = shot_walk(arrays, nd)
    states = np.random.default_rng(5).integers(0, 2 ** 64, size=(blocks, 4), dtype=np.uint64)
    det, obs = np.empty((256 * blocks, nd), dtype=np.uint8), np.empty((256 * blocks, no), dtype=np.uint8)
    assert walk.rows(states, 0, blocks, det, obs)
    rng = np.random.default_rng(6)
    every = np.arange(nd)
    touched = np.isin(every, arrays.axes[12])
    seen = 0
    for mask in (every >= 0, touched, ~touched, rng.random(nd) < 0.5, rng.random(nd) < 0.1, every < 1, every < 0):
        keep = ~det[:, mask].any(axis=1)
        for lo, hi in ((0, 1), (1, 3), (0, blocks), (0, blocks), (2, 3)) + ((0, blocks),) * 3 + ((1, 2),):
            rows = np.concatenate((det, obs), axis=1)[256 * lo:256 * hi][keep[256 * lo:256 * hi]]
            count, places, found = walk.kept(states, lo, hi, mask.astype(np.uint8), nd, 8)
            assert count == len(rows)
            np.testing.assert_array_equal(places, np.flatnonzero(rows.any(axis=1)))
            np.testing.assert_array_equal(found, rows[places])
            seen += count
    return seen


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_masked_shots_are_the_rows_that_pass(name, isa, monkeypatch):
    if isa not in _backend.native_supported_isas():
        pytest.skip(f"needs {isa}")
    monkeypatch.setattr(_backend, "_default_isa", isa)
    sampler = magic.MagicSampler(MODELS[name](), seed=1)
    if sampler.num_detectors:
        assert assert_kept(sampler._arrays, sampler.num_detectors, sampler.num_observables) > 0


@pytest.mark.parametrize("p", (0.004, 0.05, 0.4))
@pytest.mark.parametrize("circuit", [(5, (1, 2)), (40, (1, 2)), (66, (1,)), (12, (1, 2, 3), 150)])
def test_masked_shots_of_rings(circuit, p):
    """The last ones have more than 64 coins and more than 128 detectors."""
    sampler = magic.MagicSampler(magic.model(ring(*circuit, p=p)), seed=1)
    assert_kept(sampler._arrays, sampler.num_detectors, sampler.num_observables)


def test_masked_shots_of_a_memory_with_many_faults():
    """The first keys of a mask need as many candidates as the model has entries, and a change of the mask new ones."""
    sampler = magic.MagicSampler(magic.model(noisy_memory(2, 9, 17)), seed=1)
    assert_kept(sampler._arrays, sampler.num_detectors, sampler.num_observables, blocks=60)


@pytest.mark.parametrize("name", ["memory", "three gauges", "one word", "cultivation_d5", "no axes"])
@pytest.mark.parametrize("size", (5, 6, 11, 12))
def test_masked_shots_with_many_generators_in_a_mechanism(name, size):
    """Up to 11 generators take their coins from one draw, and a mechanism with 12 is left to the walk without keys."""
    sampler = magic.MagicSampler(MODELS[name](), seed=1)
    a, pack, at, found = sampler._arrays, np.asarray(sampler._arrays.walk[0]).tolist(), 0, []
    for _ in range(sampler._model.num_mechanisms):
        count, at = pack[at], at + 1
        for _ in range(count):
            end = at + 1 + 2 * pack[at]
            found.append(pack[at:end])
            at = end
    rng, joined, offsets = np.random.default_rng(size), [], []
    for _ in range(30):
        offsets.append(len(joined))
        joined.append(size)
        for i in rng.integers(len(found), size=size):
            joined += found[i]
    p = 0.03
    info = np.stack((offsets, np.full(30, p).view(np.int64)), axis=1)
    bins = (np.array([0, 30]), np.array([p]), np.array([np.log1p(-p)]), info, a.bins[4], np.zeros(0, dtype=np.int64))
    arrays = a._replace(bins=bins, walk=(np.array(joined, dtype=np.asarray(a.walk[0]).dtype), *a.walk[1:]))
    assert_kept(arrays, sampler.num_detectors, sampler.num_observables)


def widened(sampler):
    """The `MagicShotWalk` of a sampler's arrays with lanes, or None when they do not take the model."""
    a = sampler._arrays
    walk = shot_walk(a, sampler.num_detectors)
    plan = _native_walk_plan(_backend._native(), a.bins[3], a.walk[0], a.walk[4], a.bins[5], a.bins[0], 2, False)
    return walk if walk.widen(plan, a.bins) else None


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
@pytest.mark.parametrize("circuit", [
    ring(3, (1,), 0, 0.3), ring(20, (1,), 109, 0.02), ring(65, (), 0, 0.4), ring(31, (1, 2, 3), 0, 0.1),
    ring(32, (1, 2, 3), 9, 0.4), ring(12, (1, 2, 3), 150, 0.004), noisy_memory(2, 12, 12), noisy_memory(2, 3, 2),
], ids=lambda c: str(c.num_qudits))
def test_the_lanes_draw_the_same_rows(circuit, isa, monkeypatch):
    """Rows of every integer type and bit-packed ones, for any number of blocks, also from the middle of the states."""
    if isa not in _backend.native_supported_isas():
        pytest.skip(f"needs {isa}")
    monkeypatch.setattr(_backend, "_default_isa", isa)
    sampler = magic.MagicSampler(magic.model(circuit), seed=1)
    walk, nd, no = widened(sampler), sampler.num_detectors, sampler.num_observables
    states = np.random.default_rng(5).integers(0, 2 ** 64, size=(40, 4), dtype=np.uint64)
    for lo, hi, dtype in ((0, 40, np.uint8), (0, 1, np.int8), (3, 5, np.uint16), (1, 10, np.int32), (0, 17, np.int64), (4, 4, np.uint8)):
        want, got = [[np.full((256 * hi, n), 7, dtype=dtype) for n in (nd, no)] for _ in range(2)]
        assert walk.rows(states, lo, hi, *want) and walk.lanes(states, lo, hi, *got)
        assert_same(got, want)
        packed = [np.full((256 * hi, (n + 7) // 8), 7, dtype=np.uint8) for n in (nd, no)]
        assert walk.lanes(states, lo, hi, *packed, packed=True)
        for bits, rows in zip(packed, want):
            np.testing.assert_array_equal(bits[256 * lo:], np.packbits(rows[256 * lo:].astype(np.uint8), axis=1, bitorder="little"))


def test_the_lanes_refuse_what_they_do_not_draw():
    many = magic.MagicSampler(magic.model(ring(33, (1, 2, 3))), seed=1)
    general = magic.MagicSampler(magic.model(ring(20, (1, 2), table=True)), seed=1)
    for sampler in (many, general):
        assert widened(sampler) is None and not sampler._shot_walk().lanes_pay()
    memory = magic.MagicSampler(magic.model(noisy_memory(2, 12, 12)), seed=1)
    states = memory._stream.states(0, 2)
    det, obs = np.zeros((512, memory.num_detectors), dtype=np.uint8), np.zeros((512, memory.num_observables), dtype=np.uint8)
    bits = np.zeros((512, (memory.num_detectors + 7) // 8), dtype=np.uint8), np.zeros((512, 1), dtype=np.uint8)
    assert not memory._shot_walk().lanes(states, 0, 2, det, obs)
    walk = widened(memory)
    assert walk.lanes(states, 0, 2, det, obs) and walk.lanes(states, 0, 2, *bits, packed=True)
    assert not walk.lanes(states, 0, 2, det[:511], obs) and not walk.lanes(states, 0, 2, bits[0][:511], bits[1], packed=True)
    assert not walk.lanes(states, 0, 2, det, obs, packed=True) and not walk.lanes(states, 0, 2, *bits)
    assert not walk.lanes(states, 0, 2, bits[0].astype(np.int8), bits[1].astype(np.int8), packed=True)
    with pytest.raises(ValueError, match="states"):
        walk.lanes(states, 0, 3, det, obs)


def test_the_lanes_leave_circuits_that_turn_often_to_the_other_walk():
    """A shot with a rotation costs more in lanes, so they take a model only where few faults turn one."""
    assert magic.MagicSampler(magic.model(noisy_memory(2, 12, 12)), seed=1)._shot_walk().lanes_pay()
    for circuit in (ring(65, ()), ring(31, (1, 2, 3))):
        sampler = magic.MagicSampler(magic.model(circuit), seed=1)
        assert widened(sampler) and not widened(sampler).lanes_pay()


def test_the_width_of_a_value_decides_whether_the_lanes_draw_a_call(monkeypatch):
    monkeypatch.setattr(magic, "_WIDE_BUILD", (0.0, 0.0))
    model = magic.model(noisy_memory(2, 12, 12))
    narrow, wide = [magic.MagicSampler(model, seed=4, dtype=dtype) for dtype in ("auto", np.int64)]
    values = narrow.num_detectors + narrow.num_observables
    monkeypatch.setattr(magic, "_WIDE_BYTES", 2 * values / (narrow._draw_cost() / 8.0))
    assert narrow._wide_candidates(5000, False) > 0 == wide._wide_candidates(5000, False)
    assert wide._wide_candidates(5000, True) > 0
    assert all(map(np.array_equal, narrow.sample(5000), wide.sample(5000)))
    assert narrow._wide and wide._wide is None
    bits = wide.sample(5000, bit_packed=True)
    assert wide._wide           # packed rows are the same for any dtype
    assert_same(bits, tuple(np.packbits(x, axis=1, bitorder="little") for x in narrow.sample(5000)))
    assert all(map(np.array_equal, narrow.sample(5000), wide.sample(5000)))


@pytest.mark.parametrize("error", [MemoryError, KeyboardInterrupt])
def test_an_exception_while_the_lanes_are_made_does_not_rule_them_out(error, monkeypatch):
    monkeypatch.setattr(magic, "_WIDE_BUILD", (0.0, 0.0))
    model = magic.model(noisy_memory(2, 12, 12))
    sampler, other = [magic.MagicSampler(model, seed=4) for _ in range(2)]
    plan = magic._native_walk_plan

    def fails(*args):
        raise error

    monkeypatch.setattr(magic, "_native_walk_plan", fails)
    with pytest.raises(error):
        sampler.sample(5000)
    assert sampler._wide is None
    monkeypatch.setattr(magic, "_native_walk_plan", plan)
    assert_same(sampler.sample(5000), other.sample(5000, threads=1))
    assert sampler._wide


def test_a_sampler_makes_the_lanes_when_they_have_paid_for_themselves(monkeypatch):
    """Counts decide, not a clock, and no row or place in the stream depends on it."""
    monkeypatch.setattr(magic, "_WIDE_BUILD", (20.0, 30.0))  # with much noise the first call pays for them
    model = magic.model(noisy_memory(2, 12, 12))
    sizes = (1500, 300, 70, 9000, 256, 1279, 1280, 20000, 1)
    with _backend._without_native():
        old = magic.MagicSampler(model, seed=4, dtype="auto")
        rows = [old.sample(n) for n in sizes]
    new, bits = [magic.MagicSampler(model, seed=4, dtype="auto") for _ in range(2)]
    needed = magic._WIDE_BUILD[0] * model.num_mechanisms
    drawn, made = 0.0, []
    for shots, want in zip(sizes, rows):
        drawn += new._wide_candidates(shots)
        assert_same(new.sample(shots), want)
        made.append(bool(new._wide))
        assert made[-1] == (drawn >= needed)
        assert_same(bits.sample(shots, bit_packed=True), tuple(np.packbits(x, axis=1, bitorder="little") for x in want))
        # A packed call that comes before the packed limit draws dense rows, for which the lanes pay earlier.
        assert bool(bits._wide) == (drawn >= needed)
    assert not made[0] and made[-1]
    assert new._wide_candidates(1279) == 0
    want = magic.MagicSampler(model, seed=9, dtype="auto").sample(70_000, threads=1)
    for threads in (1, 3):
        got = magic.MagicSampler(model, seed=9, dtype="auto").sample(70_000, threads=threads, bit_packed=True)
        assert_same(got, tuple(np.packbits(x, axis=1, bitorder="little") for x in want))
