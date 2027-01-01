"""The event sampler: its reference in plain Python, the stored rows, and the law of both."""

import json
import random
import re
import subprocess
import sys
import textwrap
import threading
import tracemalloc
from contextlib import nullcontext

import numpy as np
import pytest

from sdim import _poisson_build as build
from sdim import _poisson_plan as plan
from sdim import _poisson_rates as rates
from sdim._backend import WRITE_CLEAR, _native, _without_native, native_supported_isas
from sdim._poisson_kernel import _WRITE_ALL, _WRITE_STREAM, EventStream
from sdim._poisson_tables import count_table
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable, _block_states, _stream_key

from . import _law
from ._jit_mode import sized
from . import _poisson_reference as reference
from .testdata import make_event_vectors as vectors

CASES = json.loads(vectors.PATH.read_text(encoding="utf-8"))


@pytest.fixture
def always_threads(monkeypatch):
    """Every call of more than one tile runs on as many threads as it may, however little work it is."""
    monkeypatch.setattr("sdim._poisson_kernel._SERIAL_NS", 0)
    monkeypatch.setattr("sdim._poisson_kernel._THREAD_NS", 1)


def _streams(dem, seed):
    """A stream of each kernel: numba's, and the native one with every instruction set of this CPU."""
    with _without_native():
        streams = [EventStream(dem, seed)]
    return streams + [EventStream(dem, seed, isa=isa) for isa in native_supported_isas()]


def _name(case):
    return f"{case['model']}-{case['q']}"


@pytest.mark.parametrize("case", CASES, ids=_name)
def test_the_reference_gives_the_stored_rows(case):
    assert vectors.make(case["q"], case["model"]) == case


def test_the_stored_rows_cover_every_kind_of_source():
    assert [(c["q"], c["model"]) for c in CASES] == [(q, m) for q in vectors.DIMENSIONS for m in vectors.MODELS]
    for q in vectors.DIMENSIONS:
        sources = rates.event_sources(vectors.mixed_model(q))
        kinds = {(s.kind, s.rate is None) for s in sources}
        few = {(rates.FIXED if q == 2 else rates.LINE, False)}
        assert kinds == few | {(rates.SPAN, False), (rates.ONCE, False), (rates.SPAN, True), (rates.ONCE, True)}
        steps = {reference.value_steps(s, q) for s in sources if s.kind == rates.SPAN}
        assert max(steps) == (1 if q < 65537 else 5)
        assert any(plan.size_class(sum(map(len, s.rows))) > 8 for s in sources)
        full = reference.blocks(rates.event_sources(vectors.full_model(q)), 1024, q)
        assert max(1024 * s.rate >> rates.RATE_BITS for b in full for s in b.sources if len(b.sources) == 1) > plan.MAX_BLOCK_EVENTS


def test_tile_sizes():
    assert [plan.tile_shots(n, 2) for n in (0, 1, 4096, 4097, 8 << 10, 1 << 22, 1 << 23, 1 << 30)] == \
        [1024, 1024, 1024, 512, 512, 1, 1, 1]
    assert [plan.tile_shots(1000, q) for q in (3, 256, 257, 65536, 65537)] == [512, 512, 256, 256, 128]
    assert [plan.values_per_word(q) for q in (2, 3, 5, 7, 256, 257, 65536, 65537, 2147483629)] == \
        [32, 20, 13, 11, 4, 3, 2, 1, 1]
    assert [plan.size_class(k) for k in (1, 2, 3, 4, 5, 7, 8, 9, 16, 17)] == [1, 2, 4, 4, 6, 8, 8, 16, 16, 32]
    # The coefficients of a span at q = 2 are bits of the field that the shot does not use.
    assert plan.MAX_TILE_SHOTS <= 1 << plan.COEFFICIENT_BIT and plan.COEFFICIENT_BIT + plan.FIELD_ROWS <= 16


def test_no_two_generators_share_a_state():
    """The states come from different words of one sequence, the upper half, which no block of today's streams uses."""
    key = _stream_key(5)
    seen = set()
    pairs = [0, 1, 2, 1000, plan.MAX_PAIRS - 1]
    for stream in range(4):
        for pair in pairs:
            seen.update(tuple(lane) for lane in reference.Generator(key, stream, pair).lanes)
    assert len(seen) == 4 * len(pairs) * 8
    states = _block_states(key, (1 << 61) + (1 << 59) + 8 * 1000, 8)
    assert states.tolist() == reference.Generator(key, 1, 1000).lanes


def test_the_ranges_of_the_seeding_sequence_do_not_meet():
    """No event stream reaches the words below 2**63, where 2**62 and up are reserved for single tableau rows."""
    start, gamma = _stream_key(5)
    back = pow(gamma, -1, 1 << 64)

    def number(state):
        """The number of the word that is `state` in the sequence, from the inverse of the output function."""
        z = state
        for shift, factor in ((31, 0x94D049BB133111EB), (27, 0xBF58476D1CE4E5B9), (30, 1)):
            x = z
            while x:
                x >>= shift
                z ^= x
            z = z * pow(factor, -1, 1 << 64) % (1 << 64)
        return ((z - start) * back - 1) % (1 << 64)

    assert [number(int(w)) for w in _block_states((start, gamma), 7, 2).ravel()] == list(range(28, 36))
    for stream in range(4):
        low, high = (1 << 63) + (stream << 61), (1 << 63) + (stream + 1 << 61) - 1
        first, last = (reference.Generator((start, gamma), stream, pair).lanes for pair in (0, plan.MAX_PAIRS - 1))
        assert number(first[0][0]) == low and number(last[-1][-1]) == high
    # The default walk for the lists of fired mechanisms starts at most at the last shot of the events, in blocks of 256.
    assert 4 * (plan.MAX_PAIRS * plan.MAX_TILE_SHOTS // 256) < 1 << 62


@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_reference_has_the_law_of_the_model(q):
    n = 4
    model = vectors.mixed_model(q)
    kept = [m for m in model.mechanisms if all(t < n for g in m.generators for t in g)]
    dem = DetectorErrorModel(q, n, 0, kept)
    assert len(kept) >= 4
    rows = np.array(reference.rows(dem, 3, 20_000), dtype=np.int64)
    assert _law.chi_square_test(rows, rows[:, :0], _law.dem_law(dem)).passed


def _random_model(q, width, mechanisms, seed, most=3, tables=False):
    """Mechanisms of one to `most` generators, with probabilities 0 and 1 among them, and tables if asked."""
    rng = random.Random(seed)
    out = []
    table = PauliTable(2, [(1, 0), (0, 1), (1, 1)], [0.02, 0.03, 0.01])
    for i in range(mechanisms):
        n = rng.randint(1, most)
        generators = [{t: rng.randrange(1, q) for t in rng.sample(range(width), rng.randint(1, 4))} for _ in range(n)]
        if n > 2 and rng.random() < 0.3:
            # Dependent generators and an empty one.
            generators[1:3] = [dict(generators[0]), {}]
        if tables and i % 5 == 0:
            out.append(ErrorMechanism(table.probability, (generators * 2)[:2], table=table))
        else:
            out.append(ErrorMechanism(rng.choice((0.0, 1e-40, 0.001, 0.02, 0.3, 1.0)), generators))
    return DetectorErrorModel(q, width - 1, 1, out)


def _same_sources(dem):
    q, width = dem.dimension, dem.num_detectors + dem.num_observables
    fast = build._prime_sources(dem, q)
    plain = build._listed_sources(rates.event_sources(dem), q, width)
    names = ["kind", "every", "rate", "rank"]
    names += ["mask_ptr"] if q == 2 else []
    names += ["rows", "entries", "target", "value"] if fast.rows is not None else []
    for name in names:
        assert np.array_equal(getattr(fast, name), getattr(plain, name)), name
    if q == 2:
        # The entries of a source can come in any order.
        source = np.repeat(np.arange(len(fast.kind)), np.diff(fast.mask_ptr))
        got, expected = (e[np.lexsort((e, source))] for e in (fast.mask_entry, plain.mask_entry))
        assert np.array_equal(got, expected)
    assert [fast.sets[i] if i >= 0 else None for i in fast.choice] == \
        [plain.sets[i] if i >= 0 else None for i in plain.choice]
    return fast


@pytest.mark.parametrize("case", CASES, ids=_name)
def test_the_builder_gives_the_sources_of_the_stored_models(case):
    _same_sources(vectors.MODELS[case["model"]][0](case["q"]))


@pytest.mark.parametrize("most, tables", [(1, False), (4, False), (7, False), (4, True)])
@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_the_builder_gives_the_sources_of_random_models(q, most, tables):
    for width in (6, 300):
        made = _same_sources(_random_model(q, width, 400, q + most, most, tables))
        assert len(made.kind) > 200
        # The short way at q = 2 is for few generators and no tables.
        assert (made.rows is None) == (q == 2 and most <= 4 and not tables)


@pytest.mark.parametrize("most, tables", [(4, False), (7, True)])
@pytest.mark.parametrize("q", [2, 3])
def test_the_kernel_equals_the_reference_on_random_models(q, most, tables):
    dem = _random_model(q, 30, 60, 5, most, tables)
    want = [list(row) for row in reference.rows(dem, 4, 300)]
    for stream in _streams(dem, 4):
        assert stream.rows(300).tolist() == want


@pytest.mark.usefixtures("always_threads")
@pytest.mark.parametrize("most, tables", [(1, False), (3, False), (4, False), (7, True), (40, True)])
@pytest.mark.parametrize("width", [30, 900, 20_000])
@pytest.mark.parametrize("q", [2, 3, 5, 7, 257, 65521, 65537, 2147483629, 4, 6, 9, 36, 1000006, 2 ** 31 - 2])
def test_every_native_kernel_equals_the_numba_kernel(q, width, most, tables):
    """Models with every size class, more events in a block than one round has, and tiles of few shots."""
    if q > 2 and width == 20_000 and most not in (1, 7):
        width = 3000
    dem = _random_model(q, width, 400, most, most, tables)
    first, *others = _streams(dem, 3)
    shots = sized(3000, 600)
    want = first.packed(shots, 2)
    assert want.any()
    for stream in others:
        assert np.array_equal(stream.packed(shots, 2), want)


@pytest.mark.parametrize("q", [4, 6, 9, 256, 65536, 2 ** 31 - 2])
def test_the_native_kernel_at_other_dimensions(q):
    dem = DetectorErrorModel(q, 60, 1, [ErrorMechanism(0.02, [{t: 1 + t % (q - 1), t + 1: q - 1}, {t // 2: q // 2 or 1}][:1 + t % 2])
                                        for t in range(60)])
    first, *others = _streams(dem, 3)
    want = first.packed(3000, 2)
    assert want.any()
    for stream in others:
        assert np.array_equal(stream.packed(3000, 2), want)


@pytest.mark.parametrize("q", [3, 127, 131, 251, 257, 2147483629])
def test_the_matrices_of_the_sources_do_not_change_the_rows(q):
    """A stream draws its first tiles from the lists of a source and later ones from matrices."""
    for width, most in ((5, 2), (17, 3), (400, 4)):
        dem = _random_model(q, width, 300, most, most, True)
        first, *others = _streams(dem, 3)
        shots = sized(1 << 15, 1 << 13)
        want = first.packed(shots, 2)
        for stream in others:
            parts = [stream.packed(n, 1) for n in (40, 1000, 1000, 6000, shots - 8040)]
            assert np.array_equal(np.concatenate(parts), want)


def test_entries_of_64_bits():
    """The entries of a model with 2**28 values in a row or more do not fit in 32 bits."""
    dem = _random_model(2, 900, 200, 6, 6, True)
    narrow = build.build_plan(dem)
    assert narrow.entry.dtype == np.uint32
    want = EventStream(dem, 3, plan=narrow).packed(3000, 1)
    wide = narrow._replace(entry=narrow.entry.astype(np.uint64))
    with _without_native():
        streams = [EventStream(dem, 3, plan=wide)]
    streams += [EventStream(dem, 3, plan=wide, isa=isa) for isa in native_supported_isas()]
    for stream in streams:
        assert np.array_equal(stream.packed(3000, 1), want)


def test_small_calls_use_one_thread(monkeypatch):
    """Waking threads for a few microseconds of work would make the call slower."""
    import sdim.dem
    asked = []
    run = sdim.dem._run_tasks
    monkeypatch.setattr(sdim.dem, "_run_tasks", lambda task, n, threads: (asked.append(threads), run(task, n, threads)))
    stream = EventStream(vectors.mixed_model(2), 1)
    stream.packed(1, 4)
    stream.packed(1_000_000, 4)
    assert asked == [1, 4]


def test_a_tile_that_an_earlier_call_began_is_no_new_work(monkeypatch):
    """A call for the rest of a tile and a part of the next draws one tile, so it starts threads only if one is worth them."""
    import sdim.dem
    from sdim._poisson_kernel import _SERIAL_NS
    asked = []
    run = sdim.dem._run_tasks
    monkeypatch.setattr(sdim.dem, "_run_tasks", lambda task, n, threads: (asked.append(threads), run(task, n, threads)))
    dem = vectors.mixed_model(2)
    want = EventStream(dem, 1).rows(4 * 1024 + 100)
    for bit_packed in (False, True):
        stream = EventStream(dem, 1)
        stream.packed(0, 4)
        stream._tile_ns = 0.7 * _SERIAL_NS
        parts = [stream.sample(100, np.uint8, bit_packed, 4)]
        del asked[:]
        parts += [stream.sample(n, np.uint8, bit_packed, 4) for n in (1024, 1024, 2048)]
        assert [k > 1 for k in asked] == [False, False, True]
        if not bit_packed:
            assert np.array_equal(np.concatenate([np.hstack(x) for x in parts]), want)


def test_the_native_kernel_checks_its_arguments():
    if _native() is None:
        return
    stream = EventStream(vectors.mixed_model(2), 1)
    size = stream.plan.shots * stream._stride
    for first, n, bytes_, isa in ((0, 1, size - 1, "scalar"), (0, 2, size, "scalar"), (-1, 1, size, "scalar"),
                                  (0, 1, size, "mmx")):
        with pytest.raises(ValueError):
            stream._rows.draw(first, n, np.empty(bytes_, np.uint8), isa)


def _native_plan(mechanisms, q, width):
    return build._native_plan(mechanisms, q, width, plan.tile_shots(width, q))


def _plans(dem):
    """The plan of the native builder, or None where it leaves the model to Python, and the plan of the numba builder."""
    width = dem.num_detectors + dem.num_observables
    native = _native_plan(dem.mechanisms, dem.dimension, width)
    with _without_native():
        return native, build.build_plan(dem)


def _assert_equal_plans(one, other):
    for field, a, b in zip(one._fields, one, other):
        assert np.array_equal(a, b) and getattr(a, "dtype", None) == getattr(b, "dtype", None), field


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65521, 65537, 2147483629, 4, 6, 9, 12, 256, 65536, 1000006, 2 ** 30, 2 ** 31 - 2])
def test_the_native_builder_gives_the_plan_of_the_numba_builder(q):
    if _native() is None:
        return
    models = [_random_model(q, width, mechanisms, seed, most)
              for most in (1, 2, 4) for width, mechanisms in ((5, 40), (40, 300), (3000, 300), (200, 3000))
              for seed in range(2)]
    # Probabilities whose count tables need the slow path, rates that round to 0, and one event in every shot.
    rng = random.Random(3)
    odd = [0.0, -0.0, 5e-324, 2.0 ** -129, 2.0 ** -128, 2.0 ** -127, 2.0 ** -60, 1e-9, 0.5, 1.0 - 2.0 ** -53, 1.0]
    models += [DetectorErrorModel(q, 6, 0, [ErrorMechanism(p, [{rng.randrange(6): rng.randrange(q) for _ in range(3)}
                                                              for _ in range(k)]) for p in odd for k in (1, 2, 3)])]
    models += [DetectorErrorModel(q, 2, 0, [ErrorMechanism(p, [{0: 1}])]) for p in odd]
    # Equal rates, whose weights are whole numbers, and a block of more events than one block may have.
    models += [DetectorErrorModel(q, 64, 0, [ErrorMechanism(p, [{t: 1}]) for t in range(64)]) for p in (1e-3, 0.99999)]
    # A floor of 2**64 - 1, from a tiny rate after a large one, and tiny rates first.
    models += [DetectorErrorModel(q, 4, 0, [ErrorMechanism(p, [{t: 1}]) for t, p in enumerate(ps)])
               for ps in ((0.5, 2.0 ** -127), (2.0 ** -127, 0.5), (0.5, 0.5, 2.0 ** -127), (2.0 ** -127, 1e-3, 2.0 ** -126, 0.5))]
    # Values that are not residues, rows of zeros, and no rows.
    models += [DetectorErrorModel(q, 4, 0, [ErrorMechanism(0.1, [{0: -1, 1: 10 ** 12, 2: q}]), ErrorMechanism(0.1, []),
                                            ErrorMechanism(0.1, [{}, {3: 2 * q}]), ErrorMechanism(0.1, [{3: 1}, {}])])]
    for dem in models:
        native, numba = _plans(dem)
        assert native is not None
        _assert_equal_plans(native, numba)
        _assert_equal_plans(_native_plan(_flat(dem), q, native.width), numba)


@pytest.mark.parametrize("q", [4, 6, 9, 12, 36, 1000006, 2 ** 31 - 2])
def test_the_native_builder_keeps_generators_at_composite_dimensions(q):
    """Rows and tables whose values share a factor with q, equal and dependent rows, rows of zeros, and tables of one object."""
    if _native() is None:
        return
    rng = random.Random(q)
    factors = [f for f in range(1, 40) if q % f == 0]
    values = [f * k % q for f in factors for k in (1, 5, q - 1)] + [q // f for f in factors[1:]] + [0, 0, 1, 1]
    for tables in (False, True):
        for width in (6, 60):
            mechanisms, kept = [], []
            for i in range(500):
                rows = [{t: rng.choice(values) for t in rng.sample(range(width), rng.randint(0, min(width, 5)))}
                        for _ in range(rng.randint(1, 6 if i % 9 else 40))]
                if i % 5 == 0:
                    rows += [dict(rows[0]), {t: v * factors[-1] % q for t, v in rows[0].items()}]
                table = None
                if tables and i % 3:
                    rows = (rows + [{}] * 4)[:rng.choice((2, 4))]
                    same = [t for t in kept if len(t.coefficients[0]) == len(rows)]
                    if same and i % 2:
                        table = rng.choice(same)
                    else:
                        found = {tuple(rng.choice(values) for _ in rows) for _ in range(rng.randint(1, 6))} - {(0,) * len(rows)}
                        table = PauliTable(len(rows), sorted(found), [rng.choice((.125, .01, 0.0)) for _ in found]) if found else None
                        kept += [table] if table is not None else []
                p = rng.choice((.001, .02, 1.0)) if table is None else float(table.probabilities.sum())
                mechanisms.append(ErrorMechanism(p, rows, table=table))
            dem = DetectorErrorModel(q, width - 1, 1, mechanisms)
            native, numba = _plans(dem)
            assert native is not None
            _assert_equal_plans(native, numba)
            _assert_equal_plans(_native_plan(_flat(dem), q, width), numba)
            assert (len(numba.choices) > 20) == tables
            first, *others = _streams(dem, 3)
            want = first.packed(2000, 1)
            assert want.any() and all(np.array_equal(stream.packed(2000, 1), want) for stream in others)


def test_the_native_builder_reduces_every_shape_of_generators():
    # The builder keeps the reduced form of small generators with the values 1 and -1 by their shape, for one q at a time.
    # There are more shapes here than it keeps, rows that cancel, and values and sizes that have no shape.
    if _native() is None:
        return
    rng = random.Random(8)
    for q in (3, 5, 3, 7, 65537, 2147483629, 3, 4, 6, 3, 9, 6, 2 ** 31 - 2, 4):
        mechanisms = []
        for i in range(2000):
            targets = rng.sample(range(40), rng.choice((2, 3, 4, 9)))
            values = (1, q - 1) if i % 8 else (1, q - 1, 2 % q, 0, -1, q + 1)
            rows = [{t: rng.choice(values) for t in rng.sample(targets, rng.randint(0, min(3, len(targets))))}
                    for _ in range(rng.randint(1, 5))]
            mechanisms.append(ErrorMechanism(rng.choice((0.001, 0.002, 0.3)), rows))
        native, numba = _plans(DetectorErrorModel(q, 38, 2, mechanisms))
        _assert_equal_plans(native, numba)
        _assert_equal_plans(_native_plan(_flat(DetectorErrorModel(q, 38, 2, mechanisms)), q, 40), numba)
        # The last target is outside the model.
        assert _native_plan([ErrorMechanism(0.1, [{0: 1, 39: 1}])], q, 40) is not None
        assert _native_plan([ErrorMechanism(0.1, [{0: 1, 40: 1}])], q, 40) is None
        assert _native_plan([ErrorMechanism(0.1, [{0: 1, -1: 1}])], q, 40) is None


def _flat(dem):
    """The mechanisms of a model as the flat arrays of the native builder, coefficients as they are."""
    generators = [g for m in dem.mechanisms for g in m.generators]
    tables = [m.table for m in dem.mechanisms if m.table is not None]
    index = iter(range(len(tables)))
    return (np.array([m.probability for m in dem.mechanisms], dtype=np.float64),
            np.cumsum([0] + [len(m.generators) for m in dem.mechanisms], dtype=np.int64),
            np.cumsum([0] + [len(g) for g in generators], dtype=np.int64),
            np.array([t for g in generators for t in g], dtype=np.int64),
            np.array([v for g in generators for v in g.values()], dtype=np.int64),
            np.array([-1 if m.table is None else next(index) for m in dem.mechanisms], dtype=np.int64)
            if tables else None, tables)


def test_native_plan_checks_the_actual_class_table_size():
    native = _native()
    if native is None:
        return
    block, limit, span, ordinary, per_word = build._plan_rules(2, 1024)
    tables = build._Tables(2)

    def make(probabilities, budget):
        mechanisms = [ErrorMechanism(p, [{0: 1}, {1: 1}]) for p in probabilities]
        return native.poisson_plan(mechanisms, ErrorMechanism, 2, 8, 1024, block, limit, span, budget, per_word,
                                   build._rate_words, build._slow_counts, tables.index, tables.parts, False)

    # Both cases have four classes in one block. The requested budget times
    # four has low limb 4, so a regression to single-limb arithmetic is cheap.
    huge = (1 << 62) + 1
    tiny = [2.0 ** e for e in (-126, -125, -124, -123)]
    expected = make(tiny, ordinary)
    assert int(expected[0][0, build.B_MANY]) >> 32 == 60
    for got, want in zip(make(tiny, huge), expected, strict=True):
        np.testing.assert_array_equal(got, want)
    with pytest.raises(ValueError, match="too many class cells"):
        make([0.125, 0.01, 0.001, 0.25], huge)
    # Each class fits on its own. The four shares add up to 5,033,164,800.
    with pytest.raises(ValueError, match="too many class cells"):
        make([1.25 * 2.0 ** e for e in (-100, -99, -98, -97)], huge)


def test_native_plan_counts_words_without_overflow():
    native = _native()
    if native is None:
        return
    # The five independent generators take one word, as do the two free ones.
    mechanism = ErrorMechanism(0.125, [{i: 1} for i in (0, 1, 2, 3, 4, 0, 2)])
    block, limit, span, cells, _ = build._plan_rules(2, 1024)
    args = ([mechanism], ErrorMechanism, 2, 8, 1024, block, limit, span, cells, (1 << 63) - 1,
            build._rate_words, build._slow_counts)
    tables = build._Tables(2)
    made = native.poisson_plan(*args, tables.index, tables.parts, False)
    assert made[0][:, build.B_VALUES].tolist() == [1]
    assert native.fired_plan(*args)[0].tolist() == [1]


def test_native_plan_refuses_invalid_rule_divisors_and_shifts():
    native = _native()
    if native is None:
        return
    tables = build._Tables(2)
    for index, value in ((0, 0), (2, -1), (2, 129), (3, 0), (4, 0)):
        limits = list(build._plan_rules(2, 1024))
        limits[index] = value
        args = ([ErrorMechanism(0.0, [{0: 1}])], ErrorMechanism, 2, 8, 1024, *limits,
                build._rate_words, build._slow_counts)
        with pytest.raises(ValueError, match="rules of a plan"):
            native.poisson_plan(*args, tables.index, tables.parts, False)
        assert native.fired_plan(*args) is None


def test_the_native_builder_checks_flat_arrays():
    if _native() is None:
        return
    probability, first, offset, target, value, _, _ = _flat(DetectorErrorModel(2, 3, 0, [
        ErrorMechanism(0.1, [{0: 1, 1: 1}, {2: 1}]), ErrorMechanism(0.2, [{1: 1}])]))
    good = (probability, first, offset, target, value)
    assert _native_plan((*good, None, []), 2, 3) is not None
    assert _native_plan((*good, np.array([-1, -1], dtype=np.int64), []), 2, 3) is not None
    for bad in ((probability, first[:-1], offset, target, value), (probability, first + 1, offset, target, value),
                (probability, first, offset[::-1].copy(), target, value), (probability, first, offset, target[:-1], value),
                (probability, first, offset[:0], target, value), (probability, first, offset, target, value[:-1])):
        with pytest.raises(ValueError):
            _native_plan((*bad, None, []), 2, 3)
    for table in ([-1, 0], [-1], [-1, -1, -1]):
        with pytest.raises(ValueError):
            _native_plan((*good, np.array(table, dtype=np.int64), []), 2, 3)
    # What Python has to refuse.
    assert _native_plan((*good, None, []), 2, 2) is None
    assert _native_plan((probability + 1, *good[1:], None, []), 2, 3) is None


def _with_sorted_entries(made):
    """A plan at q = 2 with the entries of each source in order. They are XORed, so any order gives the same rows."""
    entry = made.entry.copy()
    laid = made.blocks[made.blocks[:, build.B_WIDTH] > 0]
    starts = laid[:, build.B_ENTRY].tolist()
    # The rows of the other blocks follow. They have a fixed order.
    ends = starts[1:] + [int(made.entries[0]) or len(entry)]
    for size, start, end in zip(laid[:, build.B_WIDTH], starts, ends):
        entry[start:end].reshape(-1, size).sort(axis=1)
    return made._replace(entry=entry)


@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_native_builder_takes_tables_and_many_generators(q):
    if _native() is None:
        return
    for seed in range(12):
        dem = _random_model(q, 30, 80, seed, 7 if seed % 2 else 4, seed % 3 != 0)
        native, numba = _plans(dem)
        assert native is not None
        flat = _native_plan(_flat(dem), q, native.width)
        if q == 2:
            assert np.array_equal(EventStream(dem, 1, plan=native).rows(3000), EventStream(dem, 1, plan=numba).rows(3000))
            native, flat, numba = map(_with_sorted_entries, (native, flat, numba))
        _assert_equal_plans(native, numba)
        _assert_equal_plans(flat, numba)


def test_what_the_native_builder_leaves_to_python():
    if _native() is None:
        return
    for q in (2, 3):
        one = DetectorErrorModel(q, 2, 0, [ErrorMechanism(0.5, [{0: 1}])])
        one.mechanisms.append(ErrorMechanism(0.5, [{np.int64(1): np.int64(1)}]))
        assert _plans(one)[0] is None
        assert EventStream(one, 1).rows(2000).any(axis=0).all()
        for target in (-1, 2):
            one.mechanisms[1] = ErrorMechanism(0.5, [{target: 1}])
            with pytest.raises(ValueError):
                EventStream(one, 1)
        for p in (1.5, -0.5, float("nan")):
            bad = ErrorMechanism(0.5, [{0: 1}])
            bad.probability = p
            one.mechanisms[1] = bad
            with pytest.raises(ValueError):
                EventStream(one, 1)


@pytest.mark.parametrize("q", [2, 3])
def test_the_plan_has_the_tables_of_the_definition(q):
    dem = _random_model(q, 40, 300, 11, 6, True)
    made = build.build_plan(dem)
    expected = reference.blocks(rates.event_sources(dem), made.shots, q)
    assert len(made.blocks) == len(expected)
    for row, block in zip(made.blocks, expected):
        assert row[build.B_EVERY] == block.every
        if block.every:
            assert block.sources[0].rate is None
            continue
        k, cells = len(block.sources), block.cells or []
        assert row[build.B_MANY] == k + (sum(cells) << 32)
        # The largest rest of a word with which a candidate stays, and the class of each cell.
        bounds = [block.bound(c, s) - 1 for c, members in enumerate(block.classes) for s in members]
        table, before = [], 0
        for number, members in zip(cells, block.classes):
            table += [before + (len(members) << 32)] * number
            before += len(members)
        if not table and min(bounds) == (1 << 64) - 1:
            assert row[build.B_CELL] == -1
        else:
            words = made.cells.reshape(-1)[row[build.B_CELL]:].tolist()
            assert words[:k] == bounds
            assert words[k + k % 2:k + k % 2 + len(table)] == table
        counts = count_table(made.shots * block.mean)
        assert row[build.B_COUNT] == counts.first
        at = row[build.B_THRESHOLD]
        assert np.array_equal(made.counts[at:at + len(counts.thresholds)], counts.thresholds)


def test_the_count_tables_in_words_equal_the_exact_ones(monkeypatch):
    one = 1 << rates.RATE_BITS
    rng = random.Random(3)
    means = [1, 2, 1 << 64, one - 1, one, one + 1, 3 * one, 4096 * one, 65535 * one + 7, (1 << 16) * one]
    means += [int(one * 2.0 ** rng.uniform(-60, 16)) for _ in range(150)]
    means += [rng.randrange(1, 1 << 14) * one for _ in range(30)]
    exact = []
    monkeypatch.setattr(build, "count_table", lambda mean: exact.append(mean) or count_table(mean))
    for mean in means:
        got, expected = build._fast_count_table(mean), count_table(mean)
        assert got.first == expected.first
        assert got.thresholds.dtype == expected.thresholds.dtype
        assert np.array_equal(got.thresholds, expected.thresholds)
    # The exact way is for tiny means, where 2**64 * exp(-mean) can be within 2**-64 of an integer.
    assert exact and max(exact) < one >> 50


@pytest.mark.usefixtures("always_threads")
@pytest.mark.parametrize("case", CASES, ids=_name)
def test_the_kernel_gives_the_stored_rows(case):
    for stream in _streams(vectors.MODELS[case["model"]][0](case["q"]), case["seed"]):
        stream.rows(case["first"])
        assert vectors.digest(stream.rows(case["shots"])) == case["sha256"]


@pytest.mark.usefixtures("always_threads")
@pytest.mark.parametrize("q", [2, 3, 65537, 2147483629])
def test_threads_and_calls_do_not_change_the_rows(q):
    dem = vectors.mixed_model(q)
    whole = _streams(dem, 9)[0].packed(5000, 1)
    for threads in (1, 2, 3, 8):
        for stream in _streams(dem, 9):
            assert np.array_equal(stream.packed(5000, threads), whole)
    for stream in _streams(dem, 9):
        parts = [stream.packed(n, 2) for n in (1, 0, 7, 1015, 1, 1024, 1500, 3, 1449)]
        assert [len(p) for p in parts] == [1, 0, 7, 1015, 1, 1024, 1500, 3, 1449]
        assert np.array_equal(np.concatenate(parts), whole)
    assert not np.array_equal(EventStream(dem, 10).packed(5000, 1), whole)


@pytest.mark.parametrize("q", [4, 6, 7, 9])
def test_the_kernel_equals_the_reference_at_other_dimensions(q):
    dem = DetectorErrorModel(q, 3, 1, [ErrorMechanism(0.2, [{0: 1, 3: q - 1}]), ErrorMechanism(0.1, [{1: 2}, {2: 1}]),
                                       ErrorMechanism(1.0, [{2: 1, 3: 1}])])
    got = EventStream(dem, 4).rows(1500)
    assert got.tolist() == [list(row) for row in reference.rows(dem, 4, 1500)]


def test_a_table_with_a_sum_close_to_one():
    """1 minus the sum is 2**-106, so the rate is 73.5, above that of any other mechanism."""
    table = PauliTable(2, [(1, 0), (0, 1)], [1.0 - 2.0 ** -53, 2.0 ** -53 - 2.0 ** -106])
    dem = DetectorErrorModel(3, 2, 0, [ErrorMechanism(1.0, [{0: 1}, {1: 1}], table=table)])
    source, = rates.event_sources(dem)
    assert 73 << rates.RATE_BITS < source.rate < 74 << rates.RATE_BITS
    assert (EventStream(dem, 1).rows(2000) == [1, 0]).all()


def test_models_without_events():
    for q in (2, 3):
        for mechanisms in ([], [ErrorMechanism(0.0, [{0: 1}])], [ErrorMechanism(0.5, [{}])]):
            rows = EventStream(DetectorErrorModel(q, 3, 1, mechanisms), 1).rows(2000)
            assert rows.shape == (2000, 4)
            assert not rows.any()
        assert EventStream(DetectorErrorModel(q, 0, 0, []), 1).rows(10).shape == (10, 0)


@pytest.mark.parametrize("q", [2, 3, 5, 7])
def test_the_kernel_has_the_law_of_the_model(q):
    n = 4 if q < 7 else 3
    mechanisms = [m for m in vectors.mixed_model(q).mechanisms if all(t < n for g in m.generators for t in g)]
    dem = DetectorErrorModel(q, n, 0, mechanisms)
    assert len(mechanisms) >= 3
    rows = EventStream(dem, 21).rows(1_000_000)
    assert _law.chi_square_test(rows, rows[:, :0], _law.dem_law(dem)).passed


@pytest.mark.parametrize("name, coefficients, chances", [
    ("negative rate", lambda q: [(1, 0), (0, 1)], (0.2, 0.3)),
    ("above a half", lambda q: [(1, 0), (0, 1), (1, 1)], (0.45, 0.25, 0.2)),
    ("missing rate", lambda q: [(1, 0), (0 if q == 2 else q - 1, 1)], (0.5, 0.25)),
    ("every shot", lambda q: [(1, 0), (0, 1), (1, q - 1)], (0.5, 0.25, 0.25)),
], ids=["negative", "half", "missing", "every"])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_tables_without_rates_keep_their_law(q, name, coefficients, chances):
    table = PauliTable(2, coefficients(q), chances)
    dem = DetectorErrorModel(q, 3, 0, [
        ErrorMechanism(table.probability, [{0: 1, 1: 1}, {1: 1, 2: 1}], table=table),
        ErrorMechanism(0.1, [{0: 1}]), ErrorMechanism(0.05, [{2: 1}])])
    first, = [s for s in rates.event_sources(dem) if s.kind == rates.ONCE]
    assert (first.rate is None) == (name == "every shot")
    rows = EventStream(dem, 31).rows(200_000)
    assert _law.chi_square_test(rows, rows[:, :0], _law.dem_law(dem)).passed


def _models_of_each_kind(q):
    """Models of one or two mechanisms on four detectors, each with sources of one kind."""
    a, b = q - 1, max(1, q // 2)
    rows = [{0: 1, 1: a}, {1: 1, 2: b}, {2: 1, 3: 1}, {3: 1}]
    others = [{3: 1, 0: b}, {2: 1, 1: 1}, {1: 1}, {0: 1}]
    # At q = 2 a table with every combination has a rate for each, and one with few of them has none.
    pairs = [(c, d) for c in range(q) for d in range(q) if c or d]
    small = PauliTable(2, pairs, [(1 + i % 3) / 64 / q for i in range(len(pairs))])
    large = PauliTable(2, [(1, 0), (a, 1), (0, b)], [0.3, 0.25, 0.2])
    sure = PauliTable(2, [(1, 0), (0, 1), (a, b)], [0.25, 0.5, 0.25])
    models = {"full table": [ErrorMechanism(small.probability, rows[:2], table=small)],
              "line": [ErrorMechanism(0.2, rows[:1]), ErrorMechanism(0.1, others[1:2])],
              "once": [ErrorMechanism(large.probability, rows[1:3], table=large)],
              "sure once": [ErrorMechanism(sure.probability, rows[:2], table=sure)],
              "sure span": [ErrorMechanism(1.0, rows[:2])]}
    for n in (2, 3, 4):
        models[f"span {n}"] = [ErrorMechanism(0.2, rows[:n]), ErrorMechanism(0.1, others[:n])]
    return models


@pytest.mark.parametrize("name", list(_models_of_each_kind(3)))
@pytest.mark.parametrize("q", [2, 3, 4, 5, 6])
def test_each_kind_of_source_has_its_law(q, name):
    """Against the exact law of the model, from the lists of the numba kernel and the matrices of the native one."""
    dem = DetectorErrorModel(q, 4, 0, _models_of_each_kind(q)[name])
    kinds = {(s.kind, s.rate is None) for s in rates.event_sources(dem)}
    # At q = 2 a line has one row other than 0, and a table can have rates.
    kind = {"full": rates.ONCE if q > 2 else rates.FIXED, "line": rates.LINE if q > 2 else rates.FIXED,
            "once": rates.ONCE, "span": rates.SPAN}[name.replace("sure ", "").split()[0]]
    assert kinds == {(kind, "sure" in name)}
    law = _law.dem_law(dem)
    with _without_native():
        streams = [EventStream(dem, 17)]
    for stream in streams + [EventStream(dem, 18)]:
        rows = stream.rows(sized(2_000_000, 100_000))
        assert _law.chi_square_test(rows, rows[:, :0], law).passed


@pytest.mark.parametrize("q", [65537, 2147483629])
def test_the_kernel_has_the_law_at_large_dimensions(q):
    """The rate of non-zero values, their spread over Z_q, and fixed ratios, which need no list of all outcomes."""
    p, shots = 0.3, sized(400_000, 40_000)
    dem = DetectorErrorModel(q, 4, 0, [ErrorMechanism(p, [{0: 1, 1: 5}]), ErrorMechanism(p, [{2: 1}, {3: 1}])])
    rows = EventStream(dem, 8).rows(shots)
    assert np.array_equal(rows[:, 0] * 5 % q, rows[:, 1])
    for t in (0, 2, 3):
        hit = rows[:, t][rows[:, t] != 0]
        expected = shots * p * (1 - 1 / q)
        assert abs(len(hit) - expected) < 6 * (shots * p * (1 - p)) ** 0.5
        cells = np.bincount(hit * 16 // q, minlength=16)
        # 15 degrees of freedom: above 60 has probability below 1e-6.
        assert ((cells - len(hit) / 16) ** 2 / (len(hit) / 16)).sum() < 60


@pytest.mark.usefixtures("always_threads")
@pytest.mark.parametrize("columns", [(0, 1), (1, 0), (7, 1), (8, 3), (61, 5), (64, 1), (130, 70), (1000, 9)])
def test_samples_in_every_type_are_the_packed_rows(columns):
    width = sum(columns)
    rng = random.Random(width)
    dem = DetectorErrorModel(2, *columns, [ErrorMechanism(0.2, [{rng.randrange(width): 1, rng.randrange(width): 1}])
                                           for _ in range(2 * width)])
    calls = (3, 1021, 1, 5000, 0, 1024, 700)
    expected = _streams(dem, 5)[0].rows(sum(calls))
    det, obs = expected[:, :columns[0]], expected[:, columns[0]:]
    for number, stream in enumerate(_streams(dem, 5)):
        for dtype in (np.bool_, np.uint8, np.int16, np.uint32, np.int64, np.float32, ">i4"):
            stream._next = 0
            got = [stream.sample(n, dtype, threads=1 + i % 3) for i, n in enumerate(calls)]
            for part, whole in zip(zip(*got), (det, obs)):
                assert all(x.dtype == np.dtype(dtype) for x in part)
                assert np.array_equal(np.concatenate(part), whole.astype(dtype)), (number, dtype)
        stream._next = 0
        got = [stream.sample(n, bit_packed=True) for n in calls]
        for part, whole in zip(zip(*got), (det, obs)):
            assert np.array_equal(np.concatenate(part), np.packbits(whole.astype(np.uint8), axis=1, bitorder="little"))


@pytest.mark.parametrize("columns", [(0, 1), (1, 0), (7, 1), (31, 2), (64, 1), (130, 70), (1000, 9)])
@pytest.mark.parametrize("q", [3, 7, 251, 257, 65521, 65537, 2147483629])
def test_samples_of_residues_in_every_type(q, columns):
    width = sum(columns)
    rng = random.Random(width)
    dem = DetectorErrorModel(q, *columns, [ErrorMechanism(0.2, [{rng.randrange(width): 1, rng.randrange(width): q - 1}])
                                           for _ in range(2 * width)])
    calls = sized((3, 1021, 1, 2100, 0, 1024, 700), (3, 101, 1, 210, 0, 103, 70))
    with _without_native():
        expected = EventStream(dem, 5).rows(sum(calls))
    parts = expected[:, :columns[0]], expected[:, columns[0]:]
    for number, stream in enumerate(_streams(dem, 5)):
        # A type that is too small keeps the low bits, as astype does, and bool says which values are not 0.
        for dtype in (np.bool_, np.uint8, np.int8, np.int16, np.uint32, np.int32, np.int64, np.float32, ">i4"):
            stream._next = 0
            got = [stream.sample(n, dtype, threads=1 + i % 3) for i, n in enumerate(calls)]
            for part, whole in zip(zip(*got), parts):
                assert all(x.dtype == np.dtype(dtype) for x in part)
                assert np.array_equal(np.concatenate(part), whole.astype(dtype)), (number, dtype)


def test_the_native_writer_checks_its_arrays_of_residues():
    if _native() is None:
        return
    rows = EventStream(_random_model(257, 11, 20, 1), 1, isa="scalar")._rows
    det, obs = np.zeros((40, 10), dtype=np.int16), np.zeros((40, 1), dtype=np.int16)
    good = (0, 0, 40, det, obs, 10, 1, False, 0, "scalar")
    rows.sample(*good)
    with pytest.raises(ValueError):
        rows.sample(*good[:3], det.astype(np.uint8), obs.astype(np.uint8), *good[5:])
    with pytest.raises(ValueError):
        rows.sample(*good[:3], np.zeros((40, 10), np.uint8), np.zeros((40, 1), np.uint8), 10, 1, True, 0, "scalar")
    with pytest.raises(ValueError):
        rows.sample(*good[:4], np.zeros((40, 70), np.int16), 10, 70, *good[7:])


def test_samples_mix_with_packed_rows_and_other_dimensions():
    for q in (2, 3, 257):
        dem = _random_model(q, 40, 60, 3)
        whole = EventStream(dem, 9).rows(6000)
        for stream in _streams(dem, 9):
            det, obs = stream.sample(100)
            assert det.dtype == np.int64 and obs.shape == (100, 1)
            assert np.array_equal(np.hstack((det, obs)), whole[:100])
            assert np.array_equal(stream.rows(1500), whole[100:1600])
            assert np.array_equal(np.hstack(stream.sample(4400, np.uint16)), whole[1600:])


@pytest.mark.parametrize("columns", [6, 9, 81, 700, 4999, 5000])
@pytest.mark.parametrize("q", [2, 3, 257, 65537])
def test_rows_go_around_the_caches_unchanged(q, columns, monkeypatch):
    monkeypatch.setattr("sdim._backend.streams", lambda row_bytes, size: True)
    dem = _random_model(q, columns, 20 if columns == 5000 else 900, 4)      # with 20 the rows are cleared
    most = sized(1 << 14, 1 << 11) // (8 if columns > 1000 else 1)
    with _without_native():
        expected = EventStream(dem, 2).rows(most)
    for stream in _streams(dem, 2)[1:]:
        for dtype in (np.uint8, np.int16, np.int32, np.int64)[0 if q < 257 else 1 if q < 65537 else 2:]:
            for _ in range(2):      # the second array takes the pages of the first
                stream._next = 0
                got = stream.sample(most, dtype)
                assert np.array_equal(np.hstack(got), expected.astype(dtype))
                del got
            with monkeypatch.context() as patch:
                # The ones alone, to the new pages of a size that the pool does not have, and to those of NumPy.
                patch.setattr("sdim._poisson_kernel._POOL_BYTES", 0)
                for shots in (most - 5, most // 2 - 5, most // 2 - 5):
                    stream._next = 0
                    assert np.array_equal(np.hstack(stream.sample(shots, dtype)), expected[:shots].astype(dtype))
                    patch.setattr("sdim._backend._pool_module", lambda: None)


def test_the_size_of_the_detectors_decides_how_a_sample_is_written(monkeypatch):
    if _native() is None:
        return
    warm = True
    monkeypatch.setattr("sdim._backend.output_empty_pages", lambda shape, dtype: (np.empty(shape, dtype), warm, False))
    ways = []

    class Rows:
        def sample(self, *args):
            ways.append(args[8])

    # Rows of up to 4,096 bytes go around the caches from 48 MiB on. Longer ones are cleared or go around them from 4 MiB on,
    # and all go around them from 64 MiB on.
    for columns, dtype, limit, below, above in (
            (4_096, np.uint8, 12_288, _WRITE_ALL, _WRITE_STREAM), (512, np.int64, 12_288, _WRITE_ALL, _WRITE_STREAM),
            (256, np.uint8, 196_608, _WRITE_ALL, _WRITE_STREAM), (8_192, np.uint8, 512, _WRITE_ALL, WRITE_CLEAR),
            (1_024, np.int64, 512, _WRITE_ALL, WRITE_CLEAR), (8_192, np.uint8, 8_192, WRITE_CLEAR, _WRITE_STREAM),
            (1_024, np.int64, 8_192, WRITE_CLEAR, _WRITE_STREAM)):
        stream = EventStream(DetectorErrorModel(2, columns, 1000, [ErrorMechanism(0.1, [{0: 1, columns + 9: 1}])]), 1)
        stream._rows = Rows()
        for warm in (True, False):
            for shots in (limit - 1, limit):
                stream.sample(shots, dtype, threads=1)
                assert len(ways) == 1 and ways.pop() == (_WRITE_ALL if not warm else above if shots == limit else below)


def test_the_native_writer_checks_its_arrays():
    if _native() is None:
        return
    rows = EventStream(_random_model(2, 11, 20, 1), 1, isa="scalar")._rows
    det, obs = np.zeros((40, 10), dtype=np.int64), np.zeros((40, 1), dtype=np.int64)
    good = (0, 0, 40, det, obs, 10, 1, False, 0, "scalar")
    rows.sample(*good)
    bad = {0: -1, 1: -1, 2: 41, 3: det[:, :9].copy(), 4: obs.astype(np.uint8), 5: 9, 6: 0, 7: True, 8: 4, 9: "none"}
    for at, value in bad.items():
        with pytest.raises(ValueError):
            rows.sample(*good[:at], value, *good[at + 1:])
    with pytest.raises(ValueError):
        rows.sample(0, 0, 40, det, obs, 10, 70, False, 0, "scalar")
    with pytest.raises(ValueError):
        rows.sample(0, 0, 40, np.zeros((40, 10), np.complex128), np.zeros((40, 1), np.complex128), 10, 1, False, 0,
                    "scalar")


@pytest.mark.parametrize("mean", [1e-300, 1e-30, 1e-13, 1e-6, 0.01, 0.3, 0.999999, 1.0, 1.5, 7.0, 63.99, 700.2, 9000.0,
                                  16383.99, 16384.0, 65535.5, 65536.0])
def test_a_count_in_doubles_is_the_count_of_the_table(mean):
    # docs/design/noise-events.md, Lemma 1a.
    if _native() is None:
        return
    count, rng = _native().poisson_quick_count, random.Random(8)
    numerator, denominator = mean.as_integer_ratio()
    table = count_table(max(1, (numerator << 128) // denominator))
    thresholds = table.thresholds.tolist()

    def right(word):
        return table.first + int(np.searchsorted(table.thresholds, np.uint64(word), side="right"))

    for t in thresholds:
        # Right at a threshold, one below and one above, the doubles must leave it to the table.
        assert [count(mean, w) for w in (t - 1, t, min(t + 1, (1 << 64) - 1))] == [-1] * 3
        for bit in range(1, 63):
            for w in (t - (1 << bit), t + (1 << bit)):
                if 0 <= w < 1 << 64:
                    assert count(mean, w) in (-1, right(w))
    words = [rng.randrange(1 << 64) for _ in range(2000)]
    settled = [(count(mean, w), right(w)) for w in words]
    assert all(got == want for got, want in settled)
    # The sums that a plan keeps give the same answers, also where they leave a word open.
    near = [t + d for t in thresholds for d in (-(1 << 40), -(1 << 30), -1, 0, 1, 1 << 30, 1 << 40)]
    cells = [(k << 56) + d for k in range(257) for d in (-1, 0, 1)]
    words = [w for w in words + near + cells if 0 <= w < 1 << 64]
    assert _native().poisson_quick_counts(mean, words) == [count(mean, w) for w in words]


def test_a_count_in_doubles_has_bounds():
    if _native() is None:
        return
    for mean in (0.0, -1.0, 65537.0, float("nan"), float("inf")):
        assert _native().poisson_quick_count(mean, 1 << 63) == -1
        assert _native().poisson_quick_counts(mean, [0, 1 << 63]) == [-1, -1]


def test_a_word_next_to_a_threshold_goes_to_the_table():
    # One mechanism whose rate puts the threshold of no event as close to the word of the count as a double can.
    if _native() is None:
        return
    left = 0
    for seed in range(12):
        word = reference.Generator(_stream_key(seed), plan.DEM_STREAM, 0).step()[0]
        # Half of the values that the mechanism draws are 0 and leave no event.
        start = -np.expm1(2 * np.log(word / 2 ** 64) / 1024)
        for step in range(-3, 4):
            dem = DetectorErrorModel(2, 1, 1, [ErrorMechanism(float(start) * (1 + step * 2.0 ** -52), [{0: 1}])])
            stream = EventStream(dem, seed)
            mean = 1024 * (int(stream.plan.mean[0, 2]) + int(stream.plan.mean[0, 1]) / 2 ** 64)
            left += _native().poisson_quick_count(mean, word) == -1
            whole = EventStream(dem, seed).rows(1024)
            got = [np.hstack(stream.sample(1, np.uint8))[0] for _ in range(3)]
            assert np.array_equal(got, whole[:3])
    assert left == 12 * 7


@pytest.mark.parametrize("columns", [(20, 1), (130, 3)])
@pytest.mark.parametrize("q", [2, 3, 7, 257, 65537, 2147483629])
def test_a_few_shots_are_those_of_the_whole_tile(q, columns):
    # Tables, lists of rows and mechanisms that always fire, with calls that begin, end and cross tiles.
    width = sum(columns)
    dtype = np.uint8 if q < 256 else np.uint32
    models = [DetectorErrorModel(q, *columns, _random_model(q, width, 90, seed, 7, True).mechanisms) for seed in range(3)]
    models += [_random_model(q, width, 40, 1)]
    # One model with numba's JIT off, where the whole tile comes from the kernel as plain Python.
    for dem in sized(models, models[:1]):
        whole = EventStream(dem, 4).rows(4096)
        for calls in ([1, 1, 1, 1021, 2, 1], [32], [33, 31], [1020, 9, 5], [1000, 20, 1, 1030], [1024, 7, 7], [2047, 1, 3]):
            for stream in _streams(dem, 4):
                at = 0
                for n in calls:
                    det, obs = stream.sample(n, dtype)
                    assert np.array_equal(np.hstack((det, obs)), whole[at:at + n]), (calls, at)
                    at += n


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_the_count_tables_come_when_they_are_needed(q):
    if _native() is None:
        return
    dem = _random_model(q, 60, 90, 2)
    stream = EventStream(dem, 1)
    assert not len(stream.plan.guide) and not stream.plan.blocks[:, build.B_COUNT].any()
    full = build.build_plan(dem)
    assert len(full.guide) and np.array_equal(full.mean, stream.plan.mean)
    assert np.array_equal(stream.rows(2000), EventStream(dem, 1, plan=full).rows(2000))


@pytest.mark.parametrize("q", [2, 3, 7, 257, 65537, 2147483629])
def test_the_first_tiles_are_the_same_without_count_tables(q):
    # Calls of a whole tile and of parts, through the last tile without tables and the first with them. The plan with
    # tables, and draw, never go without.
    dem = DetectorErrorModel(q, 57, 3, _random_model(q, 60, 90, 2, 7, True).mechanisms)
    dtype = np.uint8 if q < 256 else np.uint32
    full, end = build.build_plan(dem), 7 * 1024
    want = EventStream(dem, 5, plan=full).rows(end)
    for calls in ([1024] * 7, [33, 991, 1024, 2048, 3072], [40] * 179, [3000, 2000, 2168], [7168]):
        for plan in (None, full):
            stream, at = EventStream(dem, 5, plan=plan), 0
            for n in calls:
                det, obs = stream.sample(n, dtype)
                assert np.array_equal(np.hstack((det, obs)), want[at:at + n]), (calls, at)
                at += n


@pytest.mark.parametrize("tile", [0, 1, 2])
@pytest.mark.parametrize("calls", [[3072], [1024] * 3, [100, 1000, 1972], [2000, 1072]])
def test_a_whole_tile_that_doubles_do_not_settle_takes_the_tables(tile, calls):
    # The rate puts the threshold of no event next to the word of the count of this tile.
    if _native() is None:
        return
    for seed in range(6):
        word = reference.Generator(_stream_key(seed), plan.DEM_STREAM, tile).step()[0]
        start = -np.expm1(2 * np.log(word / 2 ** 64) / 1024)
        for step in (-1, 0, 1):
            dem = DetectorErrorModel(2, 1, 1, [ErrorMechanism(float(start) * (1 + step * 2.0 ** -52), [{0: 1}])])
            stream = EventStream(dem, seed)
            assert stream.plan.shots == 1024 and len(stream.plan.blocks) == 1
            mean = 1024 * (int(stream.plan.mean[0, 2]) + int(stream.plan.mean[0, 1]) / 2 ** 64)
            assert _native().poisson_quick_count(mean, word) == -1
            want, at = EventStream(dem, seed, plan=build.build_plan(dem)).rows(3072), 0
            for n in calls:
                assert np.array_equal(np.hstack(stream.sample(n, np.uint8)), want[at:at + n])
                at += n


def test_every_kind_of_seed_gives_the_key_of_its_seed_sequence():
    dem = _random_model(2, 20, 10, 0)
    for seed in (0, 1, 7, (1 << 32) - 1, 1 << 32, (1 << 64) - 1, 1 << 64, 1 << 200, np.int64(5), np.uint64(1 << 63), [1, 2, 3],
                 (4,), True, np.random.SeedSequence(9), np.random.SeedSequence(9, spawn_key=(1,)),
                 np.random.SeedSequence(3, pool_size=8)):
        stream = EventStream(dem, seed)
        assert (stream._start, stream._gamma) == _stream_key(seed), seed
    assert EventStream(dem)._start != EventStream(dem)._start
    for bad in (-1, 1.5, "a"):
        with pytest.raises((TypeError, ValueError)):
            EventStream(dem, bad)


@pytest.mark.usefixtures("always_threads")
@pytest.mark.parametrize("q", [2, 3, 257, 65537])
def test_a_few_shots_next_to_whole_tiles_on_other_threads(q):
    # One thread draws the last shots of the first tile alone while the others make the count tables. The model has many
    # events in few blocks of the same mean, so the tables are done first.
    dem = DetectorErrorModel(q, 59, 1, [ErrorMechanism(0.02, [{i % 60: 1 + i % (q - 1)}]) for i in range(40000)])
    dtype = np.uint8 if q < 256 else np.uint32
    made = build.build_plan(dem, False)
    want = EventStream(dem, 3).rows(4 * 1024)[1000:]
    for _ in range(20):
        stream = EventStream(dem, 3, plan=made)
        stream._next = 1000
        det, obs = stream.sample(len(want), dtype, threads=4)
        assert np.array_equal(np.hstack((det, obs)), want)


@pytest.mark.parametrize("q", [2, 3, 257])
def test_threads_read_random_ranges_of_one_stream(q):
    # Every thread writes its own rows, from calls of one shot to several tiles, in a random order.
    if _native() is None:
        return
    dem = DetectorErrorModel(q, 57, 3, _random_model(q, 60, 400, 6, 7, True).mechanisms)
    dtype = np.uint8 if q < 256 else np.uint16
    end = 12 * 1024
    want = EventStream(dem, 9).rows(end)
    made = build.build_plan(dem, False)
    for round_ in range(6):
        rows = EventStream(dem, 9, plan=made)
        errors = []

        def work(number, rows=rows, errors=errors, round_=round_):
            rng = random.Random(100 * round_ + number)
            try:
                for _ in range(40):
                    n = rng.choice((1, 2, 7, 32, 33, 500, 1024, 3000))
                    first = rng.randrange(end - n)
                    det, obs = np.empty((n, 57), dtype), np.empty((n, 3), dtype)
                    middle = rng.randrange(n + 1)
                    for lo, hi in ((0, middle), (middle, n)):
                        rows._rows.sample(first, lo, hi, det, obs, 57, 3, False, 0, rows._isa)
                    if not np.array_equal(np.hstack((det, obs)), want[first:first + n]):
                        errors.append((first, n, middle))
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors


@pytest.mark.parametrize("q, dtype, bit_packed", [
    (2, np.int64, False), (2, np.bool_, False), (2, np.uint8, True), (3, np.int64, False), (3, np.uint8, False),
    (257, np.uint8, False), (257, np.int64, False)])
def test_small_calls_give_the_rows_of_a_large_one(q, dtype, bit_packed):
    # Calls of few shots take a short way, inside a tile and over the end of a cheap one.
    dem = _random_model(q, 70, 60, 8)
    want = EventStream(dem, 2).sample(5000, dtype, bit_packed)
    for stream in _streams(dem, 2):
        at = 0
        for n in [1, 64, 65, 0, 890, 4, 1, 63, 64, 900, 32, 33, 1, 0, 64, 255, 257, 1024, 7, 1025]:
            got = stream.sample(n, dtype, bit_packed)
            for a, b in zip(got, want):
                assert a.dtype == b.dtype and np.array_equal(a, b[at:at + n])
            at += n


@pytest.mark.parametrize("q", [2, 3, 4, 6, 9, 257])
@pytest.mark.parametrize("target", [17, -1, 1 << 40, 1 << 70, np.int64(17)])
def test_a_target_outside_the_model_is_refused(q, target):
    for rows in ([{target: 1}], [{0: 1, target: 1}], [{0: 1}, {target: 0}]):
        dem = DetectorErrorModel(q, 17, 0, [ErrorMechanism(0.5, rows)])
        message = re.escape(f"a generator refers to target {int(target)}, but the model has 17 detectors and 0 observables "
                            "(targets 0 to 16)")
        for native in (True, False):
            with nullcontext() if native else _without_native(), pytest.raises(ValueError, match=message):
                build.build_plan(dem)
    # The last target of the model is one of the observables.
    dem = DetectorErrorModel(q, 16, 1, [ErrorMechanism(1.0, [{16: 1}])])
    assert build.build_plan(dem).width == 17


@pytest.mark.parametrize("q", [2, 3, 4])
def test_numbers_of_numpy_do_not_overflow(q):
    dem = _random_model(q, 40, 60, 3)
    for stream in _streams(dem, 3):
        blocks = len(stream.plan.blocks)
        assert blocks > 8       # so that 2**63 shots are too many
        most = plan.MAX_PAIRS // blocks
        for number in (int, np.int64, np.uint64):
            with pytest.raises(ValueError, match="no more shots"):
                stream._check(number((1 << 62) + 1))
            with pytest.raises(ValueError, match="no more shots"):
                stream._check(number(most + 1))
            with pytest.raises(ValueError, match="no more shots"):
                stream.tiles(number((1 << 62) + 1), number(1))
            with pytest.raises(ValueError, match="no more shots"):
                stream.packed(number((1 << 63) - 1))
        rows = stream.packed(np.int64(5))
        assert type(stream._next) is int and stream._next == 5
        with pytest.raises(ValueError, match="no more shots"):
            stream.packed(np.int64((1 << 63) - 3))
        assert stream._next == 5
        stream.sample(np.int32(4))
        assert type(stream._next) is int and stream._next == 9
        assert np.array_equal(rows, stream.tiles(np.int64(0), np.uint8(1))[:5])


def test_wrong_numbers_of_shots_leave_the_stream_as_it_is():
    dem = _random_model(2, 20, 30, 5)
    whole = EventStream(dem, 3).rows(20)
    for stream in _streams(dem, 3):
        assert np.array_equal(stream.rows(7), whole[:7])
        for draw in (stream.packed, stream.sample, stream.rows):
            for bad in (-1, np.int64(-1)):
                with pytest.raises(ValueError, match="negative number of shots, -1"):
                    draw(bad)
            for bad in (1.0, "1", None):
                with pytest.raises(TypeError):
                    draw(bad)
        for first, n in ((-1, 1), (0, -1)):
            with pytest.raises(ValueError, match="Cannot draw"):
                stream.tiles(first, n)
        assert np.array_equal(stream.rows(13), whole[7:])


@pytest.mark.parametrize("q", [2, 3])
def test_the_native_sampler_checks_its_range_and_its_arrays(q):
    if _native() is None:
        return
    stream = EventStream(_random_model(q, 11, 60, 1), 1, isa="scalar")
    rows, size = stream._rows, stream.plan.shots
    det, obs = np.zeros((40, 10), dtype=np.int64), np.zeros((40, 1), dtype=np.int64)
    assert len(stream.plan.blocks) > 8      # so that its last shot is below 2**63
    top, most = (1 << 63) - 1, plan.MAX_PAIRS // len(stream.plan.blocks)
    for first in (top, top - 20, most * size + (1 << 40), most * size, most * size - 39):
        for shots in (8, 40):
            with pytest.raises(ValueError):
                rows.sample(first, 40 - shots, 40, det, obs, 10, 1, False, 0, "scalar")
    rows.sample(most * size - 40, 0, 40, det, obs, 10, 1, False, 0, "scalar")
    for first, n in ((0, 1 << 62), (0, 1 << 61), (top, 1), (most, 1), (-1, 1), (0, -1)):
        with pytest.raises(ValueError):
            rows.draw(first, n, np.zeros(0, dtype=np.uint8), "scalar")
    # An array with strides is refused, not copied.
    for bad in (np.zeros((40, 20), dtype=np.int64)[:, ::2], np.zeros((80, 10), dtype=np.int64)[::2],
                np.zeros((40, 10), dtype=np.int64, order="F")):
        with pytest.raises(TypeError):
            rows.sample(0, 0, 40, bad, obs, 10, 1, False, 0, "scalar")
    with pytest.raises(TypeError):
        rows.sample(0, 0, 40, det, np.zeros((80, 1), dtype=np.int64)[::2], 10, 1, False, 0, "scalar")


@pytest.mark.parametrize("q", [3, 257, 4093, 4099])
def test_the_native_plan_is_the_same_for_the_first_and_later_models_of_a_dimension(q):
    # The native builder makes its table of the values mod q only after q entries.
    if _native() is None:
        return
    build.build_plan(DetectorErrorModel(5, 1, 0, [ErrorMechanism(0.1, [{0: 1}])]))
    small = DetectorErrorModel(q, 12, 0, [ErrorMechanism(0.1, [{0: 1, 3: q - 1, 7: 2 % q}])])
    large = _random_model(q, 40, 3000, 6)
    for dem in (small, large, small, large):
        with _without_native():
            expected = build.build_plan(dem)
        _assert_equal_plans(build.build_plan(dem), expected)


@pytest.mark.parametrize("q", [2, 3, 257])
def test_a_mechanism_with_many_equal_generators_needs_little_memory(q):
    # Its matrix has a column for each target, not for each entry: 40,000 cells here, not 8 * 10**8.
    n = 20000
    many = DetectorErrorModel(q, 5, 0, [ErrorMechanism(0.1, [{1: 1, 3: q - 1}, {3: q - 1, 1: 1}] * (n // 2)),
                                        ErrorMechanism(0.2, [{0: 1}])])
    few = DetectorErrorModel(q, 5, 0, [ErrorMechanism(0.1, [{1: 1, 3: q - 1}]), ErrorMechanism(0.2, [{0: 1}])])
    for native in (True, False):
        with nullcontext() if native else _without_native():
            tracemalloc.start()
            try:
                made = build.build_plan(many)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            assert peak < 200 << 20
            _assert_equal_plans(made, build.build_plan(few))


@pytest.mark.parametrize("q", [3, 257])
def test_wide_mechanisms_give_the_same_plan(q, monkeypatch):
    rng = random.Random(q)
    mechanisms = [ErrorMechanism(0.1, [{t: rng.randrange(1, q) for t in rng.sample(range(30), 12)}
                                       for _ in range(rng.randint(1, 8))]) for _ in range(20)]
    dem = DetectorErrorModel(q, 30, 0, mechanisms)
    with _without_native():
        expected = build.build_plan(dem)
        monkeypatch.setattr(build, "_MANY_CELLS", 0)
        _assert_equal_plans(build.build_plan(dem), expected)


@pytest.mark.parametrize("q", [0, -3, 1 << 31, 2147483659, 4294967291, (1 << 61) - 1])
def test_a_dimension_outside_the_range_is_refused(q):
    # Products of two residues leave int64 above it.
    dem = DetectorErrorModel(q, 2, 0, [ErrorMechanism(0.5, [{0: 5, 1: 7}, {0: 5, 1: 7}])])
    for native in (True, False):
        with nullcontext() if native else _without_native(), pytest.raises(ValueError, match="needs a dimension between"):
            build.build_plan(dem)


def _run_alone(code):
    """Runs code in a process of its own, where a crash is a failed test."""
    setup = """
        import numpy as np
        import sdim._native as native
        from sdim import _poisson_build as build, _poisson_plan as rules
        from sdim._poisson_kernel import EventStream, _slow_counts
        from sdim.dem import DetectorErrorModel, ErrorMechanism

        def rows_of(q, shots, stride):
            p = build.build_plan(DetectorErrorModel(q, 9, 0, [ErrorMechanism(0.4, [{0: 1, 8: 1}])]))
            stream = EventStream(DetectorErrorModel(q, 9, 0, []), 1)
            return native.EventRows(p.blocks, p.cells, p.counts, p.guide, p.entries, p.entry, p.choice, p.choices,
                                    p.factors, p.mean, _slow_counts, shots, stride, 1, 3, 0, q, stream._nprime,
                                    rules.values_per_word(q))

        def refused(call, *args):
            try:
                call(*args)
            except ValueError:
                return
            raise AssertionError(f"{args} was not refused")
    """
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(setup) + textwrap.dedent(code)],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])


@pytest.mark.parametrize("q", [2, 3])
def test_a_tile_whose_bytes_leave_int64_is_refused(q):
    if _native() is None:
        return
    _run_alone(f"""
        for shots, stride in ((1024, 1 << 53), (1024, 1 << 54), (1024, 1 << 61), (1024, 1 << 62), (2, 1 << 62),
                              (1024, (1 << 63) - 1), (2048, 9), (1 << 62, 9), (3, 9), (0, 9), (1024, 0)):
            refused(rows_of, {q}, shots, stride)
        for shots, stride in ((1024, (1 << 53) - 1), (1, (1 << 63) - 1), (1024, 9)):
            rows_of({q}, shots, stride).draw(0, 0, np.zeros(0, dtype=np.uint8), "scalar")
        out = np.zeros(1024 * 9, dtype=np.uint8)
        rows_of({q}, 1024, 9).draw(0, 1, out, "scalar")
        assert out.any()
    """)


@pytest.mark.parametrize("q", [2, 3, 257])
def test_numbers_of_columns_near_the_end_of_int64_are_refused(q):
    if _native() is None:
        return
    _run_alone(f"""
        top = (1 << 63) - 1
        det, obs = np.zeros((4, 9), dtype=np.int64), np.zeros((4, 0), dtype=np.int64)
        bits, none = np.zeros((4, 2), dtype=np.uint8), np.zeros((4, 0), dtype=np.uint8)
        for shots, stride in ((1024, 18), (1, top), (1, 1 << 61)):
            rows = rows_of({q}, shots, stride)
            for detectors, observables in ((top, 0), (top - 1, 0), (top - 7, 7), (0, top), (top, top), (1 << 62, 1 << 62),
                                           (-1, 1), (1, -1)):
                refused(rows.sample, 0, 0, 4, det, obs, detectors, observables, False, 0, "scalar")
                refused(rows.sample, 0, 0, 4, bits, none, detectors, observables, True, 0, "scalar")
        rows = rows_of({q}, 1024, 18)
        rows.sample(0, 0, 4, det, obs, 9, 0, False, 0, "scalar")
        most = 144 if {q} == 2 else 18 if {q} == 3 else 9
        rows.sample(0, 0, 4, np.zeros((4, most), dtype=np.int64), obs, most, 0, False, 0, "scalar")
        refused(rows.sample, 0, 0, 4, np.zeros((4, most + 1), dtype=np.int64), obs, most + 1, 0, False, 0, "scalar")
    """)


@pytest.mark.parametrize("piece", [1, 1 << 14])
@pytest.mark.parametrize("q", [2, 3, 257, 65537])
def test_rows_written_in_pieces_are_those_of_one_piece(q, piece, monkeypatch):
    """The numba kernel gives whole rows, which a call writes to its arrays a piece at a time."""
    for detectors in (5, 8, 21):
        mechanisms = [ErrorMechanism(0.2, [{i: 1, (i + 1) % detectors: q - 1, detectors + i % 3: 1}]) for i in range(detectors)]
        dem = DetectorErrorModel(q, detectors, 3, mechanisms)
        with _without_native():
            for dtype, packed in ((np.int64, False), (np.uint32, False), (np.uint8, True))[:3 if q == 2 else 2]:
                whole, parts = (EventStream(dem, 4) for _ in range(2))
                for shots in (3, 700, 1, 2500, 0):
                    monkeypatch.setattr("sdim._poisson_kernel._PIECE_BYTES", 1 << 30)
                    want = whole.sample(shots, dtype, packed, threads=1)
                    monkeypatch.setattr("sdim._poisson_kernel._PIECE_BYTES", piece)
                    got = parts.sample(shots, dtype, packed, threads=1)
                    for a, b in zip(got, want):
                        assert a.dtype == b.dtype and a.shape == b.shape
                        np.testing.assert_array_equal(a, b)
        if _native() is not None:
            native = EventStream(dem, 4).sample(3204, np.int64)
            with _without_native():
                for a, b in zip(EventStream(dem, 4).sample(3204, np.int64), native):
                    np.testing.assert_array_equal(a, b)
