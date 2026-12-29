"""Short first-event choices must preserve the dense table's full word masks."""

import numpy as np
import pytest

from sdim._backend import native_available
from tests import test_short_choices as choices
from tests.test_frame_table_rows import _pauli_rows
from tests.test_pair_columns import _plan as pair_plan

pytestmark = pytest.mark.skipif(not native_available(), reason="the first-event table is native")


@pytest.mark.parametrize("width,case,sites", [
    (9, "silent", 11),          # an invisible first choice blocks a subsequent visible one
    (63, "one", 11),
    (64, "blocks", 381),       # nonzero first source in a later block
    (80, "biased01", 512),     # same row shape and choice law as biased repetition distance 9
    (129, "eight", 11),        # four words, eight alias cells
    (192, "uniform", 11),
    (193, "biased01", 512),    # five words take the generic path
    (80, "unequal", 11),       # multiple alias thresholds
    (80, "rates", 11),
    (80, "mixed", 11),
])
def test_dense_mask_choices_match_scalar_and_gate_draws(monkeypatch, width, case, sites):
    monkeypatch.setattr(choices, "_WIDTH", width)
    plan, models = choices._plan(case, sites)
    assert plan.make_table("bits")
    expected_a, expected_b, _ = choices._oracle_tile(plan, models, case, tile=1)
    initial = plan.native.bytes()
    for packed in (False, True):
        args = plan, choices._SEED, 7, 251, packed
        expected = _pauli_rows(*args, table=False)
        det, obs = _pauli_rows(*args, table=True)
        for actual, want in zip((det, obs), expected, strict=True):
            np.testing.assert_array_equal(actual, want)
        if packed:
            det = np.unpackbits(det, axis=1, bitorder="little", count=width)
        rows = slice(64 - 7, 128 - 7)
        np.testing.assert_array_equal(det[rows, 0], expected_a)
        np.testing.assert_array_equal(det[rows, -1], expected_a ^ expected_b)
        np.testing.assert_array_equal(obs[rows, 0], expected_b)
    assert plan.native.bytes() == initial


@pytest.mark.parametrize("width,obs", [(4, 0), (64, 0), (65, 1), (127, 65), (193, 1)])
def test_dense_mask_choices_xor_all_four_generators(width, obs):
    # A two-site X pair cancels the last detector. The other outcome,
    # XZ on both sites, cancels on every column. All four bits must be used.
    plan = pair_plan(width, obs=obs, channel="cancel", sites=256, extra=True)
    assert plan.shots == 64 and plan.make_table("bits")
    for first, n, packed in ((0, 64, False), (11, 197, True), (127, 131, False)):
        args = plan, 145, first, n, packed
        expected = _pauli_rows(*args, table=False)
        got = _pauli_rows(*args, table=True)
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(a, b)
        det = np.unpackbits(got[0], axis=1, bitorder="little", count=width) if packed else got[0]
        assert det[:, 0].any() and not det[:, -1].any()
