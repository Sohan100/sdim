"""The exact choice weights, exponents and setup rates of forward frame noise tables."""

from fractions import Fraction
from math import lcm, nextafter

import numpy as np
import pytest

from sdim import _frame_forward as frame
from sdim import pauli_channel, program
from sdim._poisson_rates import neg_log_ratio


_TINY = nextafter(0., 1.)


def _check(monkeypatch, params, two, q, entries, stars=False, identity=None):
    # Independent Fraction reference. Comparing the unscaled weights also checks the inputs of
    # the integer choice builder, even when two different weights would give the same odds.
    active = [(row, Fraction(float(p))) for row, p in entries if p]
    probability = sum(p for _, p in active)
    if identity is not None and active:
        probability /= probability + Fraction(float(identity))
    args = []

    def measured(n, d):
        args.append((n, d))
        return neg_log_ratio(n, d)

    monkeypatch.setattr(frame, "neg_log_ratio", measured)
    kind = frame._new_table(params, two, q)
    if not active:
        assert kind is None and not args
        return
    if probability < 1:
        rate_args = (probability.denominator - probability.numerator, probability.denominator)
        assert args == [rate_args]
        rate = neg_log_ratio(*rate_args)
        if not rate:
            assert kind is None
            return
    else:
        assert not args
        rate = None
    scale = lcm(*(p.denominator for _, p in active))
    rows = tuple(row for row, _ in active)
    weights = tuple(int(p * scale) for _, p in active)
    stars = stars and q > 2
    extra = max(sum(x != 0 for x in row) for row in rows) if stars else 0
    assert kind == frame.Kind(frame.rules.FIRST + 1 + extra, rate, 0, False, stars, rows, weights)


@pytest.mark.parametrize("q", [2, 3, 257, 65537])
@pytest.mark.parametrize("probs", [
    (0, 0, 0), (_TINY, 0., 0.), (0.25, _TINY, 0.), (nextafter(1., 0.), 0., 0.),
    (0.125, 0.375, 0.5), (10 * .001 / 11, .001 / 22, .001 / 22), (.625, np.float32(.125), Fraction(1, 5)),
])
def test_pauli_ratios(monkeypatch, q, probs):
    # Starred entries are sorted by support, even if the input order is different.
    z, x, xz = probs
    table = {"X*Z*": xz, "X*": x, "Z*": z}
    rows = [((0, 1, 0, 0), z), ((1, 0, 0, 0), x), ((1, 1, 0, 0), xz)]
    _check(monkeypatch, {"pauli_probs": table}, False, q, rows, stars=True)


@pytest.mark.parametrize("q", [2, 5, 65537])
def test_two_qudit_pauli_ratios(monkeypatch, q):
    rows = [((0, 0, 0, 1), .01), ((1, 0, 0, q - 1), .3), ((1, q - 1, 0, 0), 0.)]
    _check(monkeypatch, {"pauli_probs": dict(reversed(rows))}, True, q, rows)


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("head", [
    [1.], [0., 1.], [.1, .3, .6], [.125, .5, 0., .375], [2.**-90, .5, .5], [1., _TINY], [.75, _TINY, .25],
])
def test_prob_dist_ratios(monkeypatch, q, head):
    dist = head + [0.] * (q**4 - len(head))
    entries = [((0, 0, i // q, i % q), dist[i]) for i in range(1, len(head))]
    _check(monkeypatch, {"prob_dist": dist}, True, q, entries, identity=head[0])


def test_table_readers_still_validate_every_new_table(monkeypatch):
    calls = []
    sampler = pauli_channel.pauli_table_sampler
    cdf = program._prob_dist_cdf

    def read_table(*args):
        calls.append("pauli")
        return sampler(*args)

    def read_dist(*args):
        calls.append("dense")
        return cdf(*args)

    monkeypatch.setattr(pauli_channel, "pauli_table_sampler", read_table)
    monkeypatch.setattr(program, "_prob_dist_cdf", read_dist)
    table = {"X": 1.}
    dist = [0., 1.] + [0.] * 14
    assert frame._new_table({"pauli_probs": table}, False, 2).rate is None
    assert frame._new_table({"prob_dist": dist}, True, 2).rate is None
    table["Z"] = _TINY
    dist[0] = -0.1
    with pytest.raises(ValueError):
        frame._new_table({"pauli_probs": table}, False, 2)
    with pytest.raises(ValueError):
        frame._new_table({"prob_dist": dist}, True, 2)
    assert calls == ["pauli", "dense", "pauli", "dense"]
