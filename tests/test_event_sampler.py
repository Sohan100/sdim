"""The event sampler: its reference in plain Python, the stored rows, and the law of both."""

import json

import numpy as np
import pytest

from sdim import _poisson_plan as plan
from sdim import _poisson_rates as rates
from sdim.dem import DetectorErrorModel, _block_states, _stream_key

from . import _law
from . import _poisson_reference as reference
from .testdata import make_event_vectors as vectors

CASES = json.loads(vectors.PATH.read_text(encoding="utf-8"))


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
        few = {(rates.FIXED, False)} if q == 2 else {(rates.LINE, False)}
        assert kinds == few | {(rates.SPAN, False), (rates.ONCE, False), (rates.SPAN, True), (rates.ONCE, True)}
        steps = {reference.value_steps(s, q) for s in sources if s.kind == rates.SPAN}
        assert max(steps) == (1 if q < 65537 else 5)
        assert any(plan.size_class(sum(map(len, s.rows))) > 8 for s in sources)
        full = reference.blocks(rates.event_sources(vectors.full_model(q)), 1024)
        assert max(1024 * s.rate >> rates.RATE_BITS for b in full for s in b if len(b) == 1) > plan.MAX_BLOCK_EVENTS


def test_tile_sizes():
    assert [plan.tile_shots(n, 2) for n in (0, 1, 4096, 4097, 8 << 10, 1 << 22, 1 << 23, 1 << 30)] == \
        [1024, 1024, 1024, 512, 512, 1, 1, 1]
    assert [plan.tile_shots(1000, q) for q in (3, 256, 257, 65536, 65537)] == [512, 512, 256, 256, 128]
    assert [plan.values_per_word(q) for q in (2, 3, 5, 7, 256, 257, 65536, 65537, 2147483629)] == \
        [32, 20, 13, 11, 4, 3, 2, 1, 1]
    assert [plan.size_class(k) for k in (1, 2, 3, 4, 5, 8, 9, 16, 17)] == [1, 2, 3, 4, 8, 8, 16, 16, 32]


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


@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_reference_has_the_law_of_the_model(q):
    n = 4
    model = vectors.mixed_model(q)
    kept = [m for m in model.mechanisms if all(t < n for g in m.generators for t in g)]
    dem = DetectorErrorModel(q, n, 0, kept)
    assert len(kept) >= 4
    rows = np.array(reference.rows(dem, 3, 20_000), dtype=np.int64)
    assert _law.chi_square_test(rows, rows[:, :0], _law.dem_law(dem)).passed
