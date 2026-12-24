"""The importance weights of shots, against all outcomes of small models and on drawn shots."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from sdim._backend import _without_native, native_supported_isas
from sdim._poisson_fired import FiredLists
from sdim._poisson_kernel import EventStream
from sdim._poisson_weights import ShotWeights, weighted_mean, with_probabilities
from sdim.dem import DetectorErrorModel, ErrorMechanism, FiredMechanisms, PauliTable

from .test_fired_events import list_law, replayed, small_model


def rare_model(q, p):
    """A repetition of five places with faults of probability about p, a table among them."""
    a = q - 1
    table = PauliTable(2, [(1, 0), (0, 1), (1, a)], [p / 2, p / 4, p / 8])
    return DetectorErrorModel(q, 2, 1, [
        ErrorMechanism(p, [{0: 1}]),
        ErrorMechanism(2 * p, [{0: 1, 1: a}, {2: 1}]),
        ErrorMechanism(table.probability, [{1: 1}, {2: 1}], table=table),
        ErrorMechanism(p / 3, [{1: 1, 2: 1}]),
    ])


def as_fired(shots):
    index = [m for shot in shots for m, _ in shot]
    numbers = [n for shot in shots for _, n in shot]
    return FiredMechanisms(
        np.cumsum([0] + [len(shot) for shot in shots]), np.array(index, dtype=np.int64),
        np.cumsum([0] + [len(n) for n in numbers]), np.array([x for n in numbers for x in n], dtype=np.int64))


def every_shot(dem, drawn):
    """All shots with their probabilities in the two models, as exact products of the probabilities as floats."""
    laws = []
    for i, law in list_law(dem).items():
        m, d = dem.mechanisms[i], drawn.mechanisms[i]
        laws.append([(i, numbers, share(m, numbers, dem.dimension), share(d, numbers, dem.dimension))
                     for numbers in law])
    shots, p, r = [], [], []
    for outcomes in itertools.product(*laws):
        shots.append([(i, numbers) for i, numbers, _, _ in outcomes if numbers is not None])
        p.append(math.prod(x for _, _, x, _ in outcomes))
        r.append(math.prod(x for _, _, _, x in outcomes))
    return shots, p, r


def share(m, numbers, q):
    if m.table is None:
        p = Fraction(m.probability)
        return 1 - p if numbers is None else p / q ** len(m.generators)
    rows = [Fraction(x) for x in m.table.probabilities.tolist()]
    return 1 - sum(rows) if numbers is None else rows[numbers[0]]


@pytest.mark.parametrize("p", [0.1, 1e-3, 1e-12])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_weights_give_back_every_probability(q, p):
    """Over all shots: the weight is the ratio of the probabilities, and the weighted sum of each row is exact."""
    dem = rare_model(q, p)
    drawn = with_probabilities(dem, [0.3, 0.2, 0.45, 0.25])
    shots, wanted, had = every_shot(dem, drawn)
    assert sum(wanted) == sum(had) == 1
    weights = np.exp(ShotWeights(dem, drawn).log_weights(as_fired(shots)))
    ratio = np.array([float(a / b) for a, b in zip(wanted, had)])
    np.testing.assert_allclose(weights, ratio, rtol=1e-12)
    exact, found = {}, {}
    for row, a, b, w in zip(map(tuple, replayed(dem, shots)), wanted, had, weights.tolist()):
        exact[row] = exact.get(row, 0) + a
        found[row] = found.get(row, 0) + float(b) * w
    assert len(exact) == q ** 3
    for row, a in exact.items():
        assert found[row] == pytest.approx(float(a), rel=1e-11)
    assert p > 1e-6 or min(map(float, exact.values())) < 1e-11


@pytest.mark.parametrize("q", [2, 3, 5, 6])
def test_weights_of_every_kind_of_mechanism(q):
    """One outcome of each mechanism at a time, with probabilities 0 and 1 and generators that add nothing."""
    dem = small_model(q)
    new = [1.0 if m.probability >= 1 else 0.0 if m.probability == 0 else 0.5 for m in dem.mechanisms]
    drawn = with_probabilities(dem, new)
    weights = ShotWeights(dem, drawn)
    laws = list_law(dem)
    # The outcome that every shot of this test has for the mechanisms it doesn't vary.
    usual = {i: next(n for n in law if n is not None and share(dem.mechanisms[i], n, q) > 0) for i, law in laws.items()}
    shots, ratios = [], []
    for i, law in laws.items():
        for numbers in law:
            outcome = {**usual, i: numbers}
            a = math.prod(share(dem.mechanisms[j], n, q) for j, n in outcome.items())
            b = math.prod(share(drawn.mechanisms[j], n, q) for j, n in outcome.items())
            if b > 0:
                shots.append([(j, n) for j, n in sorted(outcome.items()) if n is not None])
                ratios.append(float(a / b))
    # The mechanism without any generator entry is in no list, and its probability has no part in the weight.
    np.testing.assert_allclose(np.exp(weights.log_weights(as_fired(shots))), ratios, rtol=1e-12)


def test_the_same_model_has_weight_one():
    dem = small_model(3)
    stream = EventStream(dem, 4)
    _, _, made = stream.sample_fired(500, FiredLists(dem, stream.plan))
    np.testing.assert_allclose(ShotWeights(dem, dem).log_weights(made), 0, atol=1e-12)


@pytest.mark.parametrize("q", [2, 3, 5])
def test_a_rare_event_from_drawn_shots(q):
    """An event that a direct run would see about once in 1e12 shots."""
    dem = rare_model(q, 1e-6)
    drawn = with_probabilities(dem, [0.3] * 4)

    def seen(rows):
        # Two mechanisms at least: no single one gives the detectors zero and the observable not.
        rows = np.asarray(rows)
        return (rows[:, 0] != 0) & (rows[:, 1] == 0) & (rows[:, 2] != 0)

    shots, wanted, _ = every_shot(dem, drawn)
    hit = seen(replayed(dem, shots)).tolist()
    exact = float(sum(a for a, h in zip(wanted, hit) if h))
    assert 1e-13 < exact < 1e-11
    weights = ShotWeights(dem, drawn)
    with _without_native():
        streams = [EventStream(drawn, 8)]
    streams += [EventStream(drawn, 8, isa=isa) for isa in native_supported_isas()]
    results = []
    for stream in streams:
        det, obs, made = stream.sample_fired(200_000, FiredLists(drawn, stream.plan))
        logs = weights.log_weights(made)
        mean, error = weighted_mean(logs, seen(np.hstack((det, obs))))
        assert abs(mean - exact) < 5 * error and error < exact / 10
        # All weights together have the mean 1.
        total, spread = weighted_mean(logs, np.ones(len(logs), dtype=bool))
        assert abs(total - 1) < 5 * spread
        results.append(logs.tobytes())
    assert len(set(results)) == 1


def test_weights_that_would_be_wrong_are_refused():
    dem = rare_model(3, 0.01)
    for new in ([0, .1, .1, .1], [1, .1, .1, .1], [.1, .1, 0, .1]):
        with pytest.raises(ValueError, match="never gives"):
            ShotWeights(dem, with_probabilities(dem, new))
    sure = with_probabilities(dem, [1, .1, .1, .1])
    with pytest.raises(ValueError, match="every shot"):
        ShotWeights(sure, dem)
    none = with_probabilities(dem, [0, .1, .1, .1])
    fires = as_fired([[], [(0, (1,))]])
    logs = ShotWeights(none, with_probabilities(dem, [.5, .1, .1, .1])).log_weights(fires)
    assert logs.tolist() == [pytest.approx(math.log(2)), -math.inf]
    with pytest.raises(ValueError, match="sizes"):
        ShotWeights(dem, rare_model(5, 0.01))
    other = DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.01, [{0: 2}])] + list(dem.mechanisms[1:]))
    with pytest.raises(ValueError, match="mechanism 0"):
        ShotWeights(dem, other)
    for bad in ([.1], [.1, .1, .1, 2], [.1, .1, .1, -1], [.1, .1, .1, math.nan]):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            with_probabilities(dem, bad)
    with pytest.raises(ValueError, match="no shares"):
        with_probabilities(with_probabilities(dem, [.1, .1, 0, .1]), [.1] * 4)
    with pytest.raises(ValueError, match="two shots"):
        weighted_mean(np.zeros(1), np.ones(1, dtype=bool))
