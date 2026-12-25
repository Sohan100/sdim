"""The lists of fired mechanisms of the event sampler: the exact law of their rules, and the lists that are drawn."""

import itertools
import random
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from sdim._backend import _native, _without_native, native_supported_isas
from sdim._model_store import ModelStore
from sdim import _poisson_fired
from sdim._poisson_fired import FiredLists, build_fired_plan
from sdim._poisson_kernel import EventStream
from sdim._poisson_rates import FIXED, LINE, ONCE, RATE_BITS, subgroup_rate
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable

from . import _fired_reference as fired
from . import _law
from . import _poisson_reference as reference
from .test_dem_fired import random_model
from .test_model_store import noisy_circuit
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


def assert_same(one, other):
    for a, b in zip(one, other, strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("q", [2, 3, 5, 6])
def test_the_kernels_have_the_law_of_the_model(q):
    dem = small_model(q)
    for seed, (stream, lists) in enumerate(streams(dem, 31)[::max(1, len(native_supported_isas()))]):
        # Each stream reads other shots, so that they are tests of their own.
        stream._next = seed << 20
        det, obs, made = stream.sample_fired(150_000, lists)
        patterns(dem, lists_of(made))
        assert_same(dem.apply_fired(made), (det, obs))


@pytest.mark.parametrize("q", [2, 3, 5, 7, 257, 65537, 2147483629])
def test_the_rows_are_the_same_with_and_without_lists(q):
    dem = random_model(q, 4, n_mech=120)
    for stream, lists in streams(dem, 12):
        alone = EventStream(dem, 12).sample(6000)
        det, obs, made = stream.sample_fired(6000, lists)
        assert_same((det, obs), alone)
        assert_same(dem.apply_fired(made), alone)


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("table", [False, True])
def test_lists_of_a_large_model_add_up_to_its_rows(q, table):
    """3000 mechanisms of one, two and four sparse generators, with small probabilities as in a code's model."""
    rng = np.random.default_rng(q)
    n, mechanisms = 600, []
    pauli = PauliTable(2, [(1, 0), (0, 1), (q - 1, 1)], [1e-3, 2e-3, 5e-4])
    for i in range(3000):
        size = 2 if table and i % 3 == 0 else int(rng.choice((1, 2, 4)))
        generators = [{int(t): int(v) for t, v in zip(rng.choice(n, 3, replace=False), rng.integers(1, q, 3))}
                      for _ in range(size)]
        if size == 4:
            generators[3] = dict(generators[0])
        if table and i % 3 == 0:
            mechanisms.append(ErrorMechanism(pauli.probability, generators, table=pauli))
        else:
            mechanisms.append(ErrorMechanism(float(rng.choice((1e-3, 4e-3))), generators))
    dem = DetectorErrorModel(q, n - 2, 2, mechanisms)
    results = []
    for stream, lists in streams(dem, 3):
        det, obs, made = stream.sample_fired(5000, lists)
        assert_same(dem.apply_fired(made), (det, obs))
        results.append(made)
        fired_per_shot = np.diff(made.offsets)
        mean = sum(m.probability for m in mechanisms)
        assert abs(fired_per_shot.mean() - mean) < 6 * (mean / 5000) ** 0.5
        # In the order of the model, each at most once in a shot.
        inside = np.ones(len(made.mechanism_index), dtype=bool)
        inside[made.offsets[:-1][fired_per_shot > 0]] = False
        assert (np.diff(made.mechanism_index)[inside[1:]] > 0).all()
    for made in results[1:]:
        assert_same(results[0], made)


@pytest.mark.parametrize("q", [2, 3, 6, 65537])
def test_calls_and_threads_do_not_change_the_lists(q, monkeypatch):
    monkeypatch.setattr("sdim._poisson_kernel._THREAD_NS", 1)
    dem = small_model(q)
    expected = lists_of(streams(dem, 2)[0][0].sample_fired(9000, streams(dem, 2)[0][1])[2])
    for number in range(len(streams(dem, 2))):
        for threads in (1, 2, 5):
            stream, lists = streams(dem, 2)[number]
            got, rows = [], []
            for shots in (1, 3, 0, 1020, 1, 2000, 5975):
                det, obs, made = stream.sample_fired(shots, lists, threads=threads)
                got += lists_of(made)
                rows.append(np.hstack((det, obs)))
            assert got == expected
            assert np.array_equal(np.concatenate(rows), EventStream(dem, 2).rows(9000))


def test_a_model_with_small_tiles():
    """Rows so wide that a tile has few shots."""
    n = 1 << 21
    for q in (2, 3):
        dem = DetectorErrorModel(q, n, 0, [ErrorMechanism(0.3, [{i * 1000: 1}, {i * 1000 + 7: 1}]) for i in range(2000)]
                                 + [ErrorMechanism(0.4, [{5: 1}])])
        found = []
        for stream, lists in streams(dem, 6):
            assert stream.plan.shots < 32
            det, _, made = stream.sample_fired(9, lists)
            assert_same(dem.apply_fired(made), (det, np.zeros((9, 0))))
            found.append(made)
        for made in found[1:]:
            assert_same(found[0], made)


def test_models_without_events_have_empty_lists():
    for q in (2, 3, 6):
        for mechanisms in ([], [ErrorMechanism(0.0, [{0: 1}])], [ErrorMechanism(0.5, [{}])]):
            for stream, lists in streams(DetectorErrorModel(q, 3, 1, mechanisms), 1):
                for shots in (0, 5):
                    made = stream.sample_fired(shots, lists)[2]
                    assert lists_of(made) == [[]] * shots
        # Only zero events: nothing is drawn for the rows.
        dem = DetectorErrorModel(q, 3, 1, [ErrorMechanism(0.5, [{0: 0}])])
        for stream, lists in streams(dem, 1):
            det, _, made = stream.sample_fired(20_000, lists)
            assert not det.any() and abs(len(made.mechanism_index) - 10_000) < 500


def test_the_count_tables_of_the_lists_come_when_they_are_needed():
    if not native_supported_isas():
        return
    dem = random_model(3, 5, n_mech=90)
    stream = EventStream(dem, 1)
    lists = FiredLists(dem, stream.plan)
    few = stream.sample_fired(10, lists)[2]
    whole = EventStream(dem, 1)
    many = whole.sample_fired(9000, lists)[2]
    assert lists._counts is not None
    assert lists_of(many)[:10] == lists_of(few)


def test_the_native_lists_check_their_arguments():
    if not native_supported_isas():
        return
    dem = small_model(3)
    stream = EventStream(dem, 1)
    lists = FiredLists(dem, stream.plan)
    p = stream.plan
    blocks, counts, guide = lists._counted(p)
    good = [blocks, p.cells, counts, guide, p.mean, p.choice, p.choices, int(stream._start), int(stream._gamma),
            stream._stream, 0, np.zeros(4, dtype=np.int64), "scalar"]
    part = lists._rows.draw(*good)
    index, numbers = part.sizes
    for i, bad in ((0, blocks[:-1]), (4, p.mean[:-1]), (10, -1), (12, "mmx")):
        with pytest.raises(ValueError):
            lists._rows.draw(*[bad if k == i else x for k, x in enumerate(good)])
    with pytest.raises(ValueError):
        lists._rows.write(part, np.empty(index + 1, np.int64), np.empty(index, np.int64), np.empty(numbers, np.int64), 0)
    with pytest.raises(ValueError, match="between 2"):
        FiredLists(DetectorErrorModel((1 << 31) + 11, 1, 0, []), p._replace(dimension=(1 << 31) + 11))


@pytest.mark.parametrize("q", [2, 3])
def test_a_model_of_arrays_keeps_them(q):
    """Lists from a model that holds arrays don't make its list of mechanisms, and are those of the same list."""
    circuit = noisy_circuit(q, 0)
    dem = DetectorErrorModel.from_circuit(circuit)
    if type(dem.__dict__["mechanisms"]) is not ModelStore:
        pytest.skip("from_circuit made a list")
    stream = EventStream(dem, 3)
    made = stream.sample_fired(500, FiredLists(dem, stream.plan))
    assert type(dem.__dict__["mechanisms"]) is ModelStore
    listed = DetectorErrorModel(q, dem.num_detectors, dem.num_observables, list(dem.mechanisms))
    stream = EventStream(listed, 3)
    for a, b in zip(made, stream.sample_fired(500, FiredLists(listed, stream.plan))):
        assert_same(a, b) if isinstance(a, tuple) else np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(_native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", [2, 3, 5, 65537, 2147483629])
def test_both_builders_give_the_same_plan(q, monkeypatch):
    """The native builder gives every array of the Python builder, for lists of mechanisms and for models of arrays."""
    rng = random.Random(q)
    chances = [0.0, 1.0, 1e-300, 1e-17, 1e-6, 0.001, 0.0011, 0.3, 0.999, 1 - 2**-53]
    models = [DetectorErrorModel.from_circuit(noisy_circuit(q, 1))]
    for _ in range(60):
        width, most = rng.choice([1, 3, 6, 30]), rng.choice([2, 4, 7])
        mechanisms = []
        for _ in range(rng.choice([0, 1, 5, 40])):
            generators = []
            for _ in range(rng.randint(0, most)):
                targets = rng.sample(range(width), rng.randint(0, min(width, rng.choice([1, 2, 4, 12]))))
                generators.append({t: rng.choice([0, 1, 1, q - 1, rng.randrange(q), -1, q + 1]) for t in targets})
            mechanisms.append(ErrorMechanism(rng.choice([*chances, rng.random()]), generators))
        models.append(DetectorErrorModel(q, width - 1, 1, mechanisms))
    for dem in models:
        plan = EventStream(dem, 0).plan
        made = _poisson_fired._native_fired_plan(dem, q, plan.width, plan.shots)
        assert made is not None
        with monkeypatch.context() as patch:
            patch.setattr(_poisson_fired, "_native_fired_plan", lambda *_: None)
            slow = build_fired_plan(dem, plan)
        for name, a, b in zip(made._fields, made, slow):
            assert a.dtype == b.dtype and np.array_equal(a, b), name
