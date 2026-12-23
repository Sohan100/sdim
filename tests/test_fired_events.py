"""The lists of fired mechanisms of the event sampler: the exact law of their rules, and the lists that are drawn."""

import itertools
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from sdim._backend import _native, _without_native, native_supported_isas
from sdim._poisson_fired import FiredLists
from sdim._poisson_kernel import EventStream
from sdim._poisson_rates import FIXED, LINE, ONCE, RATE_BITS, subgroup_rate
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable

from . import _fired_reference as fired
from . import _law
from . import _poisson_reference as reference
from .test_dem_fired import random_model
from .testdata.make_event_vectors import mixed_model


def small_model(q):
    """Few numbers for each mechanism, with every way in which a list says more than a row."""
    a = q - 1
    two = PauliTable(2, [(1, 0), (0, 1), (1, 1)], [0.05, 0.1, 0.02])
    skew = PauliTable(2, [(1, 0), (0, 1)], [0.02, 0.2])
    full = PauliTable(2, [(1, 0), (0, 1), (1, a)], [0.25, 0.25, 0.5])
    return DetectorErrorModel(q, 3, 1, [
        ErrorMechanism(0.3, [{0: 1}]),
        ErrorMechanism(0.2, [{0: 1, 1: a}, {2: 1}]),
        ErrorMechanism(0.25, [{1: a}, {1: 1}]),             # one effect in q ways
        ErrorMechanism(0.15, [{0: 1}, {}, {2: a}]),         # an empty generator
        ErrorMechanism(0.2, [{0: 1}, {1: 1}, {0: 1, 1: a}]),
        ErrorMechanism(0.1, [{3: 0}]),                      # listed, and never seen in a row
        ErrorMechanism(0.4, [{}]),                          # never listed
        ErrorMechanism(1.0, [{3: 1}]),
        ErrorMechanism(1.0, [{0: 0}, {}]),
        ErrorMechanism(0.0, [{1: 1}]),
        ErrorMechanism(two.probability, [{0: 1}, {1: 1}], table=two),
        ErrorMechanism(two.probability, [{2: 1}, {2: 1}], table=two),   # rows with one effect
        ErrorMechanism(two.probability, [{}, {3: 1}], table=two),       # a row without effect
        ErrorMechanism(two.probability, [{}, {3: 0}], table=two),       # no row with an effect
        ErrorMechanism(skew.probability, [{0: 1}, {3: 1}], table=skew),
        ErrorMechanism(full.probability, [{0: 1}, {}], table=full),     # fired in every shot, sometimes without effect
        ErrorMechanism(full.probability, [{0: 0}, {}], table=full),
    ])


def list_law(dem):
    """For each mechanism in the lists a dict from its numbers to their probability, None if it isn't fired."""
    q, out = dem.dimension, {}
    for i, m in enumerate(dem.mechanisms):
        if m.probability <= 0 or not any(map(len, m.generators)):
            continue
        if m.table is not None:
            law = {(k,): p for k, p in enumerate(m.table.probabilities.tolist())}
        else:
            n = q ** len(m.generators)
            law = {c: m.probability / n for c in itertools.product(range(q), repeat=len(m.generators))}
        law[None] = 1 - m.probability
        out[i] = law
    return out


@pytest.mark.parametrize("q", [2, 3, 5, 6])
def test_every_coefficient_tuple_has_the_same_rate(q):
    """Lemma 4 by enumeration, in exact fractions: each tuple of a mechanism has events at rate / q**generators."""
    dem = small_model(q)
    mechanisms, sources = fired.parts_of(dem)
    checked = 0
    for m in mechanisms:
        if m.table is not None or not m.listed or m.probability == 0:
            continue
        n = len(m.generators)
        rates = dict.fromkeys(itertools.product(range(q), repeat=n), Fraction(0))
        words = list(itertools.product(range(q), repeat=len(m.kernel)))

        def add(rate, start):
            for c in words:
                made = [(s + sum(x * row[g] for x, row in zip(c, m.kernel))) % q for g, s in enumerate(start)]
                rates[tuple(made)] += Fraction(rate, len(words))

        mine = [s for s in sources if s.mechanism == m.number]
        for s in mine:
            few = {FIXED: [(1,)], LINE: [(x,) for x in range(1, q)]}.get(s.kind)
            few = few or list(itertools.product(range(q), repeat=len(s.rows)))
            for factors in few:
                add(Fraction(1 << RATE_BITS if s.rate is None else s.rate, len(few)), m.solution(s, factors))
        zero = m.zero_rate()
        if zero != 0:
            add(1 << RATE_BITS if zero is None else zero, [0] * n)
        total = subgroup_rate(m.probability)
        # An event in every shot has no rate, and must be the only event.
        assert total is not None or len(mine) + (zero is None) == 1 and zero in (0, None)
        total = 1 << RATE_BITS if total is None else total
        assert all(abs(rate - Fraction(total, q ** n)) <= 2 for rate in rates.values())
        checked += 1
    assert checked == 8


@pytest.mark.parametrize("q", [2, 3, 5, 6])
def test_every_row_of_a_table_has_its_probability(q):
    """Lemma 5 by enumeration: the law of the effect from the rates, times the choice among the rows with it."""
    dem = small_model(q)
    mechanisms, sources = fired.parts_of(dem)
    with localcontext() as context:
        context.prec = 60
        unit = Decimal(1 << RATE_BITS)

        def exact(x):
            return Decimal(x.numerator) / Decimal(x.denominator)

        for m in mechanisms:
            if m.table is None:
                continue
            law = {(): Decimal(1)}
            for s in (s for s in sources if s.mechanism == m.number):
                hit = Decimal(1) if s.rate is None else 1 - (-Decimal(s.rate) / unit).exp()
                if s.kind == ONCE:
                    kinds = [(fired.frozen(m.effect(c, s.rows)), hit * w / sum(s.weights))
                             for c, w in zip(s.choices, s.weights)]
                else:
                    # An odd number of events of a fixed row at q = 2.
                    kinds = [(s.rows[0], (1 - (-2 * Decimal(s.rate) / unit).exp()) / 2)]
                new = {e: p * (1 - sum(p for _, p in kinds)) for e, p in law.items()}
                for effect, p in kinds:
                    for old, p0 in law.items():
                        both = fired.frozen(fired.combination((1, 1), (old, effect), q))
                        new[both] = new.get(both, 0) + p * p0
                law = new
            zero = m.zero_rate()
            found = {}
            for effect, rows in m.effects.items():
                share = law[effect]
                if effect == ():
                    share *= 1 if zero is None else 1 - (-Decimal(zero) / unit).exp()
                for k, p in rows:
                    found[k] = share * exact(p / sum(p for _, p in rows))
            for k, p in enumerate(m.table.probabilities.tolist()):
                assert abs(found[k] - Decimal(p)) < Decimal(10) ** -36, (m.number, k)


def patterns(dem, lists):
    """Chi squared of the numbers of each mechanism, and of those of each pair of neighbours together."""
    law = list_law(dem)
    each = {i: [dict(shot).get(i) for shot in lists] for i in law}
    assert all(m in law for shot in lists for m, _ in shot)
    keys = sorted(law)
    for i, j in zip(keys, keys[1:] + keys[:1]):
        counts = {}
        for pair in zip(each[i], each[j]):
            counts[pair] = counts.get(pair, 0) + 1
        statistic = cells = rest = expected_rest = 0
        for (a, p), (b, r) in itertools.product(law[i].items(), law[j].items()):
            expected, seen = len(lists) * p * r, counts.pop((a, b), 0)
            if p * r == 0:
                assert seen == 0
            elif expected < 8:
                rest, expected_rest = rest + seen, expected_rest + expected
            else:
                statistic, cells = statistic + (seen - expected) ** 2 / expected, cells + 1
        assert not counts
        if expected_rest >= 8:
            statistic, cells = statistic + (rest - expected_rest) ** 2 / expected_rest, cells + 1
        if cells > 1:
            assert _law.chi_square_survival(statistic, cells - 1) > 1e-6, (i, j)


def replayed(dem, lists):
    """The rows that the lists add up to, in plain Python."""
    q, out = dem.dimension, []
    for shot in lists:
        row = [0] * (dem.num_detectors + dem.num_observables)
        for m, numbers in shot:
            mechanism = dem.mechanisms[m]
            if mechanism.table is not None:
                (k,) = numbers
                numbers = mechanism.table.coefficients[k].tolist()
            for a, generator in zip(numbers, mechanism.generators, strict=True):
                for t, v in generator.items():
                    row[t] = (row[t] + a * v) % q
        out.append(row)
    return out


@pytest.mark.parametrize("q", [2, 3, 5, 6])
def test_the_reference_lists_have_the_law_of_the_model(q):
    dem = small_model(q)
    lists = fired.lists(dem, 5, 20_000)
    patterns(dem, lists)
    assert replayed(dem, lists[:2000]) == reference.rows(dem, 5, 2000)


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_the_reference_lists_add_up_to_the_rows(q):
    for dem in (mixed_model(q), random_model(q, 3), small_model(q)):
        lists = fired.lists(dem, 7, 40, first=1000)
        assert sum(map(len, lists)) > 40
        assert replayed(dem, lists) == reference.rows(dem, 7, 40, first=1000)


def streams(dem, seed):
    """Pairs of a stream and its lists: numba's, and the native ones with every instruction set of this CPU."""
    with _without_native():
        out = [EventStream(dem, seed)]
    out += [EventStream(dem, seed, isa=isa) for isa in native_supported_isas()]
    return [(stream, FiredLists(dem, stream.plan)) for stream in out]


def lists_of(made):
    """The lists of a FiredMechanisms in the form of the reference."""
    offsets, index, at, numbers = (a.tolist() for a in made)
    assert offsets[0] == at[0] == 0 and offsets[-1] == len(index) and at[-1] == len(numbers)
    return [[(index[e], tuple(numbers[at[e]:at[e + 1]])) for e in range(lo, hi)] for lo, hi in zip(offsets, offsets[1:])]


@pytest.mark.parametrize("q", [2, 3, 5, 6, 7, 65537, 2147483629])
def test_the_kernels_give_the_lists_of_the_reference(q):
    models = [small_model(q)] + ([] if q == 6 else [mixed_model(q), random_model(q, 3), random_model(q, 8, n_mech=90)])
    for dem in models:
        expected = fired.lists(dem, 9, 1100)
        for stream, lists in streams(dem, 9):
            _, _, made = stream.sample_fired(1100, lists)
            assert all(a.dtype == np.int64 for a in made)
            assert lists_of(made) == expected
