"""Small calls of a CompiledDemSampler: however the shots are split, the rows are those of one call."""

import random
import threading

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim import dem as dem_module
from sdim.dem import DetectorErrorModel, ErrorMechanism

DIMENSIONS = (2, 3, 5, 7, 65537, 2147483629)


def model(q, detectors=13, observables=2, mechanisms=40, seed=0):
    rng = random.Random(seed)
    made = []
    for _ in range(mechanisms):
        targets = rng.sample(range(detectors + observables), 3)
        generators = [{t: rng.randrange(1, q) for t in targets} for _ in range(rng.randrange(1, 3))]
        made.append(ErrorMechanism(rng.choice((0.4, 0.1, 1e-3)), generators))
    return DetectorErrorModel(q, detectors, observables, made)


def table_model(q):
    circuit = Circuit(3, q)
    circuit.add_gate("N1", 0, noise_channel="d", prob=0.3)
    probabilities = [0.0] * q ** 4
    probabilities[1], probabilities[q + 1] = 0.2, 0.1
    probabilities[0] = 0.7
    circuit.add_gate("N2", 0, 1, prob_dist=probabilities)
    circuit.add_gate("CNOT", 0, 2)
    circuit.add_gates("M", [0, 1, 2])
    for k in range(3):
        circuit.add_gate("DETECTOR", expr=f"rec[-{k + 1}]")
    return DetectorErrorModel.from_circuit(circuit)


def dense(rows, width):
    return np.unpackbits(rows, axis=1, count=width, bitorder="little")


def splits(rng, total, sizes):
    while total:
        n = min(total, rng.choice(sizes))
        yield n
        total -= n


def check(dem, sizes, total=1500, seed=5, dtype=np.int64, kinds=("dense",), **options):
    """Splits `total` shots into calls of `sizes` and of `kinds`, against one call of a sampler of the same seed."""
    rng = random.Random(seed)
    want = [a.copy() for a in dem.compile_sampler(seed, dtype=dtype, **options).sample(total)]
    sampler = dem.compile_sampler(seed, dtype=dtype, **options)
    at, got = 0, []
    for n in splits(rng, total, sizes):
        kind = rng.choice(kinds)
        now = [a[at:at + n] for a in want]
        if kind == "packed":
            det, obs = sampler.sample(n, bit_packed=True)
            assert det.dtype == obs.dtype == np.uint8
            assert (det.shape, obs.shape) == tuple((n, (a.shape[1] + 7) // 8) for a in now)
            rows = dense(det, now[0].shape[1]), dense(obs, now[1].shape[1])
        elif kind == "sparse":
            sparse, obs = sampler.sample_sparse(n)
            det = np.zeros_like(now[0])
            det[np.repeat(np.arange(n), np.diff(sparse.offsets)), sparse.detector_index] = sparse.value
            rows = det, obs
        elif kind == "fired":
            rows = sampler.sample(n, return_fired=True)[:2]
        elif kind == "into":
            rows = tuple(np.full_like(a, 1) for a in now)
            sampler.sample_into(*rows)
        else:
            rows = sampler.sample(n)
            assert all(a.dtype == b.dtype and a.shape == b.shape for a, b in zip(rows, now, strict=True))
            got.append((rows, [a.copy() for a in rows]))
        assert all((a == b).all() for a, b in zip(rows, now, strict=True)), (kind, at, n)
        at += n
    # The arrays are the caller's. Later calls don't write to them.
    for rows, before in got:
        assert all((a == b).all() and a.flags.writeable and a.flags.c_contiguous for a, b in zip(rows, before, strict=True))


@pytest.mark.parametrize("q", DIMENSIONS)
def test_every_split_gives_the_rows_of_one_call(q):
    for dtype in ("auto", np.int64):
        check(model(q), (1,), 600, dtype=dtype)
        check(model(q), (64,), dtype=dtype)
        check(model(q), (1, 2, 31, 32, 33, 100, 255, 256, 257, 600), 4000, dtype=dtype)


@pytest.mark.parametrize("q", (2, 3))
def test_calls_of_all_kinds_continue_one_stream(q):
    kinds = ("dense", "dense", "sparse", "fired", "into") + (("packed", "packed") if q == 2 else ())
    for seed in range(12):
        check(model(q, seed=seed), (1, 5, 33, 64, 200, 256, 300), 3000, seed, kinds=kinds)


def test_packed_calls():
    for detectors, observables in ((13, 2), (8, 8), (64, 1), (3, 0), (1, 9)):
        check(model(2, detectors, observables), (1, 7, 64, 90), 2000, kinds=("packed",))
        check(model(2, detectors, observables), (1, 7, 64, 90), 2000, kinds=("packed", "dense"), dtype=np.uint8)


def test_other_models():
    for q in (2, 3):
        check(table_model(q), (1, 40, 64), 1200, kinds=("dense", "sparse"))
        check(model(q), (1, 40, 64, 300), 1500, fast=True)
        check(DetectorErrorModel(q, 4, 1, []), (1, 64), 300)
        check(DetectorErrorModel(q, 0, 3, [ErrorMechanism(0.3, [{1: 1}])]), (1, 64), 600)
        check(DetectorErrorModel(q, 3, 0, [ErrorMechanism(0.3, [{1: 1}]), ErrorMechanism(1.0, [{2: 1}])]), (1, 64), 600)
    check(model(2), (1, 30, 64), 1500, kinds=("dense", "packed"), fast=True)


def test_wide_rows_come_from_the_pool_or_from_numpy():
    dem = model(2, 2000, 3, 300)
    check(dem, (60, 200), 1500)
    want, sampler = dem.compile_sampler(4).sample(700), dem.compile_sampler(4)
    first = sampler.sample(100)
    with _backend._without_pool():
        second = sampler.sample(100)
    assert second[0].base is None and second[0].flags.owndata
    third = sampler.sample(500, postselect=[0])
    keep = want[0][200:, 0] == 0
    assert (np.concatenate((first[0], second[0])) == want[0][:200]).all()
    assert (third[0] == want[0][200:][keep]).all() and third[2] == 500 - keep.sum()


@pytest.mark.usefixtures("streams_of_2_0")
def test_calls_with_kept_rows_make_no_new_buffers():
    if _backend._native() is None:
        return
    rng = random.Random(2)
    sampler = model(2).compile_sampler(1, dtype=np.uint8)
    seen = {}       # keeps the arrays alive, so that no two have one id
    for n in [1] * 1000 + [100] * 200 + [64] * 200 + [128, 40] * 50 + [rng.choice((1, 7, 64, 255)) for _ in range(500)]:
        sampler.sample(n)
        blocks = [block[1] for block in sampler._spare]
        if getattr(sampler._rest, "det", None) is not None:
            blocks.append(sampler._rest.det)
        assert len(set(map(id, blocks))) == len(blocks) <= 2
        seen.update((id(block), block) for block in blocks)
    assert len(seen) == 2


def test_other_kinds_of_calls_leave_no_more_than_two_spare_blocks():
    if _backend._native() is None:
        return
    rng = random.Random(4)
    sampler = model(2).compile_sampler(1, dtype=np.uint8)
    for _ in range(1000):
        sampler.sample(rng.choice((1, 60, 128, 200)), rng.random() < 0.3, bit_packed=rng.random() < 0.3)
        assert len(sampler._spare) <= 2 and len({form for form, _, _ in sampler._spare}) <= 1


def test_large_blocks_are_not_kept_twice():
    sampler = DetectorErrorModel(2, 5000, 1, [ErrorMechanism(0.3, [{1: 1, 4999: 1, 5000: 1}])]).compile_sampler(1)
    want = DetectorErrorModel(2, 5000, 1, [ErrorMechanism(0.3, [{1: 1, 4999: 1, 5000: 1}])]).compile_sampler(1).sample(600)
    rows = []
    for _ in range(6):
        rows.append(sampler.sample(100))
        assert not sampler._spare
    assert all((np.concatenate([r[k] for r in rows]) == want[k]).all() for k in (0, 1))


@pytest.mark.usefixtures("streams_of_2_0")
def test_a_draw_that_raises_leaves_the_stream_where_it_was(monkeypatch):
    want = model(3).compile_sampler(2).sample(1000)
    sampler = model(3).compile_sampler(2)
    rows = [sampler.sample(100), sampler.sample(100)]

    def stop(*_, **__):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        # The next call needs another block, and every way to one passes here.
        patch.setattr(_backend, "native_isa", stop)
        patch.setattr("sdim.dem._draw_blocks", stop)
        with pytest.raises(KeyboardInterrupt):
            sampler.sample(100)
    rows += [sampler.sample(100) for _ in range(8)]
    for k in (0, 1):
        assert (np.concatenate([r[k] for r in rows]) == want[k]).all()


def test_threads_share_a_sampler():
    want = model(3).compile_sampler(2).sample(8 * 300)
    sampler = model(3).compile_sampler(2)
    got, start = [], threading.Barrier(8)

    def run():
        start.wait()
        rows = [np.concatenate(sampler.sample(1 + k % 3), axis=1) for k in range(150)]
        got.append(np.concatenate(rows))

    threads = [threading.Thread(target=run) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    whole = np.concatenate(want, axis=1)
    assert sorted(map(tuple, np.concatenate(got).tolist())) == sorted(map(tuple, whole.tolist()))


def test_arguments_are_checked_as_before():
    sampler = model(3).compile_sampler(1)
    for used in range(2):
        with pytest.raises(ValueError):
            sampler.sample(5, bit_packed=True)
        with pytest.raises(ValueError):
            sampler.sample(-1)
        with pytest.raises(TypeError):
            sampler.sample(1.5)
        assert sampler.sample(0)[0].shape == (0, 13)
        assert sampler.sample(np.int64(2))[0].shape == (2, 13)


@pytest.mark.parametrize("first", (1, 2, 31, 32, 33))
@pytest.mark.parametrize("observables", (0, 1, 9))
def test_first_packed_rows_are_those_of_a_whole_block(first, observables):
    dem = model(2, detectors=21, observables=observables)
    for seed in range(5):
        want = dem.compile_sampler(seed).sample(600, bit_packed=True)
        sampler = dem.compile_sampler(seed)
        got = [sampler.sample(n, bit_packed=True) for n in (first, 5, 300, 595 - first - 300)]
        for k in range(2):
            assert np.array_equal(np.concatenate([rows[k] for rows in got]), want[k])
            for rows in got:
                assert rows[k].dtype == np.uint8 and rows[k].flags.c_contiguous and rows[k].flags.writeable


@pytest.mark.usefixtures("streams_of_2_0")
def test_first_packed_rows_are_drawn_alone():
    if _backend._native() is None:
        return
    sampler = model(2).compile_sampler(1)
    sampler.sample(3, bit_packed=True)
    assert type(sampler._rest) is dem_module._Undrawn and sampler._rest.used == 3


def test_a_refused_packed_call_does_not_move_the_sampler():
    dem = model(3)
    sampler = dem.compile_sampler(1)
    with pytest.raises(ValueError):
        sampler.sample(1, bit_packed=True)
    assert all(np.array_equal(a, b) for a, b in zip(sampler.sample(5), dem.compile_sampler(1).sample(5)))


@pytest.mark.parametrize("q", (2, 3))
def test_few_blocks_give_the_rows_of_many_on_every_instruction_set(q, monkeypatch):
    """Calls of 1 to 9 blocks, whole and cut, against the first rows of one call of 40 blocks."""
    dem = model(q, detectors=30, mechanisms=300, seed=3)
    monkeypatch.setattr(_backend, "native_isa", lambda: "scalar")
    whole = {packed: dem.compile_sampler(8, dtype=np.uint8).sample(40 * 256, bit_packed=packed)
             for packed in ((False, True) if q == 2 else (False,))}
    for isa in _backend.native_supported_isas() if _backend._native() is not None else ("scalar",):
        monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
        for packed, want in whole.items():
            for shots in [*range(256, 2305, 256), 257, 511, 700, 1000, 2047, 2100, 40 * 256]:
                got = dem.compile_sampler(8, dtype=np.uint8).sample(shots, bit_packed=packed)
                assert all(np.array_equal(a, b[:shots]) for a, b in zip(got, want)), (isa, packed, shots)


@pytest.mark.parametrize("threads", (1, 2, 3, 4, 7))
def test_few_blocks_for_each_thread_give_the_same_rows(threads, monkeypatch):
    dem = model(2, detectors=30, mechanisms=300, seed=4)
    want = dem.compile_sampler(9, dtype=np.uint8).sample(37 * 256 + 5, bit_packed=True)
    monkeypatch.setattr(dem_module, "_SAMPLE_PARALLEL_WORK", 0)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: threads)
    for blocks in (2, 3, 5, 8, 9, 17, 37):
        for packed in (True, False):
            rows = dem.compile_sampler(9, dtype=np.uint8).sample(blocks * 256 + 5, bit_packed=packed)
            for a, b in zip(rows, want):
                assert np.array_equal(a if packed else np.packbits(a, axis=1, bitorder="little"), b[:blocks * 256 + 5])
