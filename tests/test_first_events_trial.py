"""First Pauli choices on whole qubit tiles match a run through the gates."""

import numpy as np
import pytest

from sdim import Circuit
from sdim._backend import native_available
from sdim._frame_draws import FIRST
from sdim._frame_forward import ForwardShots, _counter, plan_of
from sdim._poisson_plan import FRAME_STREAM
from tests._poisson_reference import Generator
from tests.test_frame_table_rows import _pauli_rows

pytestmark = pytest.mark.skipif(not native_available(), reason="the first-event loop is native")


def _plan(c, tile):
    c.add_gates("M", list(range(c.num_qudits)))
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2] + rec[-1]")
    plan = plan_of([c], c.num_qudits, 2)
    assert plan.native is not None and plan.shots == tile
    blocks, kinds = plan.native.parts()
    assert all(b[0] == FIRST + 1 and b[1] == 1 and not b[5] for b in blocks)
    assert all(k[1] == 0 and k[4] > 0 for k in kinds)     # a choice table for every kind
    return plan, blocks, kinds


def _proposals(plan, seed):
    # The first word of each block in tile zero decides between the bitmap and the hash table.
    key = ForwardShots(plan, seed, plan.shots, from_table=False).key
    count = _counter(plan.means)
    return [count(b, Generator(key, FRAME_STREAM, b).step()[0]) for b in range(plan.n_blocks)]


def _compare(plan, seed, first=0):
    # Cross several complete tiles then stop in a partial tile. Reuse the worker and its scratch space.
    for packed, sets in ((False, "places"), (True, "bits")):
        args = plan, seed, first, 4 * plan.shots + 7, packed
        expected = _pauli_rows(*args, table=False)
        assert expected[0].any() and expected[1].any()
        assert plan.make_table(sets)
        for a, b in zip(expected, _pauli_rows(*args, table=True), strict=True):
            np.testing.assert_array_equal(a, b)
    return expected[0][:, 0]


@pytest.mark.parametrize("seed,proposals,hits", [
    (74, 63, [467, 731]),
    (57, 64, [301, 509]),
])
def test_first_invisible_pauli_excludes_a_second_visible_hit(seed, proposals, hits):
    # One shot has Z then X and one has X then Z. Only the latter flips the detector.
    c = Circuit(2, 2)
    c.add_gate("N1", 0, pauli_probs={"X": 1 / 32, "Z": 1 / 32})
    plan, blocks, kinds = _plan(c, 1024)
    assert len(blocks) == len(kinds) == 1
    assert _proposals(plan, seed) == [proposals]
    rows = _compare(plan, seed)
    assert sorted(rows[hits]) == [0, 1]


@pytest.mark.parametrize("p,proposals", [
    (1 / 4096, [278, 2]),      # over 64 proposals but fewer than 512 in the full block
    (1 / 1024, [1069, 13]),    # direct bitmap for the full block, hash table for the tail
])
def test_first_event_full_bitmap_and_sparse_tail(p, proposals):
    c = Circuit(2, 2)
    c.add_gates("N1", [0] * 16384, pauli_probs={"Z": p})
    c.add_gates("N1", [0] * 257, pauli_probs={"X": p})
    plan, blocks, kinds = _plan(c, 64)
    assert len(kinds) == 2
    assert [tuple(b[2:5]) for b in blocks] == [(0, 0, 16384), (0, 16384, 257)]
    assert all(b[6] for b in blocks)     # same rate, different choices in the two blocks
    assert _proposals(plan, 47) == proposals
    _compare(plan, 47)


@pytest.mark.parametrize("mixed", [False, True])
def test_first_choice_uses_its_own_kind_and_last_pauli_slot(mixed):
    c = Circuit(3, 2)
    # The first group is silent. Its kind is 0. The second has a nonzero common kind, or
    # two kinds with unequal rates. Only Z on the second target survives the two H gates.
    c.add_gates("N1", [2] * 5, pauli_probs={"Z": 1 / 8})
    c.add_gate("H", 1)
    left = {"Z,I": 3 / 8, "I,Z": 1 / 8}
    right = {"I,X": 5 / 32, "I,Z": 1 / 4} if mixed else left
    for table in (left, right, left, right):
        c.add_gates("N2", [0] * 128, [1] * 128, pauli_probs=table)
    c.add_gate("H", 1)
    plan, blocks, kinds = _plan(c, 64)
    assert len(kinds) == 2 + mixed
    assert [b[2] for b in blocks] == [1, 1, 0]      # larger rates come first
    assert blocks[1][3] > 0 and all(b[6] == (not mixed) for b in blocks[:2])
    _compare(plan, 19, first=1)
