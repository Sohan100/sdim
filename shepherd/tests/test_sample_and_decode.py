"""
The loop that samples and decodes (docs/design/sample-and-decode.md) against two separate calls: the same predictions, counts and
place of the sampler, bit for bit.
"""

import numpy as np
import pytest
from sdim import _backend
from sdim.dem import DetectorErrorModel, ErrorMechanism

from shepherd.decoder import Decoder
from shepherd.decoders import _sample_decode as loop

pytestmark = pytest.mark.skipif(not hasattr(_backend._native(), "sample_decode"), reason="needs sdim's C++ extension")

PRIMES = (2, 3, 5, 65537)


@pytest.fixture(autouse=True, params=(0, 1), ids=("loop", "short runs apart"))
def fewest(request, monkeypatch):
    """With 0 a run of a few shots goes through the loop too."""
    monkeypatch.setattr(loop, "_FEWEST_TILES", request.param)


def chain(q, detectors=40, p=0.02, observables=2, sure=False):
    """Two rows of detectors with errors between neighbours, ends at a boundary, and observables that some errors move."""
    rng = np.random.default_rng(q * 1000 + detectors)
    half = detectors // 2

    def error(at, rate):
        moved = {detectors + o: int(rng.integers(1, q)) for o in range(observables) if rng.random() < 0.3}
        return ErrorMechanism(rate, [{**at, **moved}])

    errors = []
    for row in range(2):
        first = row * half
        errors += [error({first: 1}, p), error({first + half - 1: q - 1}, p)]
        errors += [error({first + a: q - 1, first + a + 1: 1}, p * rng.uniform(0.5, 1.5)) for a in range(half - 1)]
    errors += [error({a: q - 1, a + half: 1}, p / 2) for a in range(half)]
    if sure:    # a uniform multiple in every shot
        errors.append(error({3: 1}, 1 - 1 / q))
    return DetectorErrorModel(q, detectors, observables, errors)


def compiled(name, dem, **options):
    return Decoder.lookup(name)(**options).compile_decoder_for_dem(dem)


def sampler_of(dem, before=0, seed=7):
    sampler = dem.compile_sampler(seed, dtype="auto")
    if before:
        sampler.sample(before)
    return sampler


def apart(dem, decoder, shots, before=0, postselect=None):
    """What the loop has to give, from `sample_sparse` and the decoder's own call, and the rows after it."""
    sampler = sampler_of(dem, before)
    if postselect is None:
        rows, obs = sampler.sample_sparse(shots)
        discards = 0
    else:
        rows, obs, discards = sampler.sample_sparse(shots, postselect=postselect)
    found, large = loop._decoded(decoder, rows.offsets, rows.detector_index, rows.value, dem.num_observables)
    wrong = int((found != obs).any(axis=1).sum())
    return (shots, wrong, discards, int(np.count_nonzero(large))), found, sampler.sample(5)


def check(dem, decoder, shots, before=0, postselect=None, threads=1):
    counts, found, after = apart(dem, decoder, shots, before, postselect)
    sampler = sampler_of(dem, before)
    made = loop.count_errors(sampler, decoder, shots, postselect=postselect, predictions=postselect is None, threads=threads)
    assert made[:4] == counts
    if postselect is None:
        assert made.predictions.dtype == np.int64 and np.array_equal(made.predictions, found)
    for a, b in zip(sampler.sample(5), after):
        assert np.array_equal(a, b)
    return made


@pytest.mark.parametrize("threads", (1, 4))
@pytest.mark.parametrize("weighting", (None, "both"))
@pytest.mark.parametrize("q", PRIMES)
def test_union_find(q, weighting, threads):
    dem = chain(q)
    decoder = compiled("union_find", dem, _weighting=weighting)
    size = sampler_of(dem)._events.plan.shots
    assert size == 1024
    made = check(dem, decoder, 9 * size + 17, threads=threads)
    assert made.errors > 0
    for before, shots in ((0, 1), (0, size - 1), (0, size), (0, size + 1), (size - 1, 1), (size - 1, 2), (size, size), (5, 20),
                          (5, size - 5), (3, 3 * size), (0, 0), (7, 0)):
        check(dem, decoder, shots, before, threads=threads)


@pytest.mark.parametrize("threads", (1, 4))
@pytest.mark.parametrize("q", (2, 4, 6, 65537))
def test_no_decoder(q, threads):
    dem = chain(q, sure=q < 7)
    decoder = compiled("none", dem)
    for before, shots in ((0, 5000), (1000, 48), (1023, 2), (1024, 1024)):
        check(dem, decoder, shots, before, threads=threads)


@pytest.mark.parametrize("q", PRIMES)
def test_postselection(q):
    dem = chain(q)
    decoder = compiled("union_find", dem)
    for chosen in ([], [0, 5, 39], list(range(40)), np.arange(40) % 3 == 0):
        for threads in (1, 4):
            made = check(dem, decoder, 5000, 100, postselect=np.asarray(chosen, dtype=bool if len(chosen) and type(chosen) is
                                                                        np.ndarray else np.int64), threads=threads)
        assert (made.discards > 0) == (len(chosen) > 0)


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_shots_that_the_kernel_leaves(q):
    """With a lower limit it leaves some or all of the shots, and Python decodes them with the same limits."""
    dem = chain(q, p=0.05)
    decoder = compiled("union_find", dem, max_cluster_cells=1)
    left = []
    decoded = loop._decoded
    for limit in (1, 6, 40):
        want = apart(dem, decoder, 3000, 50)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(loop, "DENSE_FALLBACK_MAX_CELLS", limit)
            patch.setattr(loop, "_decoded", lambda *args: left.append(len(args[1]) - 1) or decoded(*args))
            for threads in (1, 4):
                sampler = sampler_of(dem, 50)
                made = loop.count_errors(sampler, decoder, 3000, predictions=True, threads=threads)
                assert made[:4] == want[0] and np.array_equal(made.predictions, want[1])
    assert max(left) > 1000 > min(left) > 0


def test_large_clusters_are_counted():
    dem = chain(3, p=0.05)
    decoder = compiled("union_find", dem, max_cluster_cells=8)
    made = check(dem, decoder, 4000, threads=4)
    assert 0 < made.sparse_path_shots < 4000


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_many_native_calls_and_several_runs(q, monkeypatch):
    dem = chain(q)
    decoder = compiled("union_find", dem)
    monkeypatch.setattr(loop, "_LEFT_BYTES", 1)
    for threads in (1, 3):
        check(dem, decoder, 8000, 500, threads=threads)
    sampler, whole = sampler_of(dem), apart(dem, decoder, 6000)
    parts = [loop.count_errors(sampler, decoder, n, predictions=True) for n in (1, 1022, 2, 3000, 1975)]
    assert np.array_equal(np.concatenate([part.predictions for part in parts]), whole[1])
    assert sum(part.errors for part in parts) == whole[0][1]


@pytest.mark.parametrize("q", (2, 3, 65537))
@pytest.mark.parametrize("p", (1e-4, 0.2))
def test_rows_from_the_events_and_through_dense_tiles(q, p):
    dem = chain(q, 200, p)
    check(dem, compiled("none", dem), 4000, 10, threads=4)
    check(dem, compiled("union_find", dem), 1500, 10, threads=4)


@pytest.mark.parametrize("isa", ("avx512", "avx2", "neon", "scalar"))
def test_instruction_sets(isa):
    for q in (2, 3):
        dem = chain(q)
        decoder = compiled("union_find", dem)
        want = apart(dem, decoder, 3000)
        sampler = sampler_of(dem)
        sampler._events._isa = isa
        try:
            made = loop.count_errors(sampler, decoder, 3000, predictions=True)
        except ValueError:
            pytest.skip("not on this machine")
        assert made[:4] == want[0] and np.array_equal(made.predictions, want[1])


def test_small_models():
    for detectors, observables, errors in ((3, 0, [ErrorMechanism(0.1, [{0: 1, 1: 1}])]), (0, 2, [ErrorMechanism(0.1, [{0: 1}])]),
                                           (3, 1, []), (1, 1, [ErrorMechanism(0.3, [{0: 1, 1: 1}])])):
        dem = DetectorErrorModel(2, detectors, observables, errors)
        for name in ("none", "union_find"):
            decoder = compiled(name, dem)
            if loop.count_errors(sampler_of(dem), decoder, 10) is not None:
                check(dem, decoder, 3000, 3, threads=2)


def test_a_call_that_raises_leaves_the_place(monkeypatch):
    dem = chain(2, p=0.05)
    decoder = compiled("union_find", dem, max_cluster_cells=1)
    sampler = sampler_of(dem, 10)

    def broken(*args):
        raise RuntimeError("stop")

    monkeypatch.setattr(loop, "DENSE_FALLBACK_MAX_CELLS", 0)
    monkeypatch.setattr(loop, "_decoded", broken)
    with pytest.raises(RuntimeError, match="stop"):
        loop.count_errors(sampler, decoder, 5000)
    assert np.array_equal(sampler.sample(9)[0], sampler_of(dem, 10).sample(9)[0])


def test_what_the_loop_refuses():
    dem = chain(2)
    sampler, decoder = sampler_of(dem), compiled("union_find", dem)
    with pytest.raises(ValueError, match="negative number|cannot draw"):
        loop.count_errors(sampler, decoder, -1)
    with pytest.raises(ValueError, match="no predictions"):
        loop.count_errors(sampler, decoder, 5, postselect=[1], predictions=True)
    with pytest.raises(ValueError, match="different models"):
        loop.count_errors(sampler, compiled("union_find", chain(2, 30)), 5)
    assert loop.count_errors(sampler, object(), 5) is None
    assert loop.count_errors(object(), decoder, 5) is None
