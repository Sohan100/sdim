"""The blocks of docs/design/noise-events.md: the bounds of its lemmas, by exact integers, and the law of classes of rates."""

import random
from fractions import Fraction

import numpy as np
import pytest

from sdim import _poisson_plan as plan
from sdim._poisson_kernel import EventStream
from sdim._poisson_rates import FIXED, RATE_BITS, Source, event_sources
from sdim.dem import DetectorErrorModel, ErrorMechanism

from . import _law
from . import _poisson_reference as reference
from .test_event_sampler import _streams

WORD = 1 << 64
# A probability below 1 has a rate below 37 * 2**RATE_BITS, so this is the largest e with 2**(e - 1) < rate <= 2**e.
MOST = RATE_BITS + 6


def _source(rate, target=0):
    return Source(FIXED, rate, (((target, 1),),), (), ())


def _words(block, index):
    """How many of the 2**64 words choose source `index` of the block and keep it."""
    number, before = 0, 0
    while index >= before + len(block.classes[number]):
        before += len(block.classes[number])
        number += 1
    n, i = len(block.classes[number]), index - before
    bound = block.bound(number, block.sources[index])
    # The low half of (word times m) is y, and y is in low .. high - 1.
    low, high = -(-i * WORD // n), min(WORD, -(-(i * WORD + bound) // n))
    if block.cells is None:
        return high - low
    m, start = sum(block.cells), sum(block.cells[:number])
    return sum(-(-(c * WORD + high) // m) + (-(c * WORD + low) // m) for c in range(start, start + block.cells[number]))


def _random_sources(rng):
    exponents = rng.choice([
        range(MOST + 1), rng.sample(range(MOST + 1), rng.randint(1, 30)), range(60, 60 + rng.randint(1, 40))])
    sources = []
    for e in exponents:
        least, most = (1 << e - 1) + 1 if e else 1, 1 << e
        for _ in range(rng.choice([1, 1, 2, 3, 40])):
            sources.append(_source(rng.choice([least, most, rng.randint(least, most)]), len(sources)))
    rng.shuffle(sources)
    return sources


@pytest.mark.parametrize("seed", range(8))
def test_the_bounds_of_the_lemmas(seed):
    rng = random.Random(seed)
    for _ in range(12):
        shots = 1 << rng.randint(0, 10)
        sources = _random_sources(rng)
        blocks = reference.blocks(sources, shots, 2)
        assert sorted(s.rows[0][0][0] for b in blocks for s in b.sources) == list(range(len(sources)))
        for block in blocks:
            rates = sum(s.rate for s in block.sources)
            assert rates <= block.mean and 16 * block.mean < 2 * 17 * rates
            assert len(block.sources) == 1 or shots * block.mean << 4 <= 17 * plan.MAX_BLOCK_EVENTS << RATE_BITS
            if block.cells is not None:
                assert sum(block.cells) < 33 * len(block.classes) and len(block.classes) <= MOST + 1
            for index in {0, len(block.sources) - 1, rng.randrange(len(block.sources))}:
                exact = Fraction(block.sources[index].rate, block.mean)
                error = abs(Fraction(_words(block, index), WORD) / exact - 1)
                assert error <= Fraction(1, 1 << (42 if block.cells is None else 30))


@pytest.mark.parametrize("seed", range(3))
def test_the_words_of_a_source(seed):
    """`_words` against the choice itself, at the ends of the intervals and at random words."""
    rng = random.Random(seed)
    for _ in range(20):
        for block in reference.blocks(_random_sources(rng), 1, 2)[:4]:
            # Every word chooses one source or none, so the counts are at most all words.
            total = sum(_words(block, i) for i in range(len(block.sources)))
            assert total <= WORD
            got = sum(block.pick(rng.getrandbits(64)) is not None for _ in range(400))
            assert abs(got / 400 - total / WORD) < 0.15


def _every_exponent(q):
    """A model with a rate in each class that a probability can have."""
    return DetectorErrorModel(q, 200, 0, [
        ErrorMechanism(1 - 2.0 ** (k - MOST - 1) if k > RATE_BITS else 2.0 ** (k - RATE_BITS - 1), [{k: 1}])
        for k in range(1, MOST + 1)] + [ErrorMechanism(1 - 2.0 ** -53, [{190: 1}]), ErrorMechanism(1.0, [{191: 1}])])


@pytest.mark.parametrize("q", [2, 3])
def test_a_model_with_every_class_of_rates(q):
    dem = _every_exponent(q)
    exponents = {(s.rate - 1).bit_length() for s in event_sources(dem) if s.rate}
    assert len(exponents) > RATE_BITS
    want = reference.rows(dem, 4, 40)
    for stream in _streams(dem, 4):
        assert stream.rows(40).tolist() == want
        assert stream.sample(3)[0].shape == (3, 200)


@pytest.mark.parametrize("rates", [
    pytest.param([0.3, 0.29, 0.2, 0.11, 0.06, 0.03, 0.012, 0.007], id="many classes"),
    pytest.param([0.2, 0.19, 0.18, 0.17, 0.16, 0.15, 0.14, 0.13], id="one class"),
    pytest.param([0.4, 1e-3, 0.4, 2e-3, 0.4, 3e-3, 0.4, 0.05], id="far apart"),
])
@pytest.mark.parametrize("q", [2, 3])
def test_the_law_of_a_block_of_different_rates(q, rates):
    dem = DetectorErrorModel(q, 4, 0, [
        ErrorMechanism(p, [{k % 4: 1}] if k < 4 else [{k % 4: 1, (k + 1) % 4: q - 1}]) for k, p in enumerate(rates)])
    most = max(len(b.classes) for b in reference.blocks(event_sources(dem), 1024, q))
    assert most > 1 or max(rates) < 2 * min(rates)
    for seed, stream in enumerate(_streams(dem, 40)):
        if seed in (0, 1):
            rows = stream.rows(400_000)
            assert _law.chi_square_test(rows, rows[:, :0], _law.dem_law(dem)).passed


def test_large_classes_are_cut_into_blocks_of_their_own():
    # The first class has 35.7 events in a shot, and a block at most 16.
    dem = DetectorErrorModel(2, 200, 0, [ErrorMechanism(0.3, [{k: 1}]) for k in range(200)]
                             + [ErrorMechanism(0.001, [{k: 1}]) for k in range(50)])
    blocks = reference.blocks(event_sources(dem), 1024, 2)
    assert [len(b.sources) for b in blocks] == [89, 89, 22, 50]
    want = EventStream(dem, 8).rows(20_000)
    assert reference.rows(dem, 8, 30) == want[:30].tolist()
    # A mechanism adds a uniform value with its probability.
    assert np.all(np.abs(want.mean(axis=0) - 0.15) < 0.02)
