"""Lists of fired mechanisms that are kept between calls: the same lists for any calls, and few draws."""

import threading

import numpy as np
import pytest

from sdim._poisson_fired import FiredLists
from sdim._poisson_kept import KeptLists
from sdim._poisson_kernel import EventStream
from sdim.dem import FiredMechanisms, _fired_rows
from .test_fired_events import assert_same, lists_of, small_model, streams

SIZE = 64


class Drawer:
    """Known lists of 1024 shots, and which parts of them were drawn."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        fired = rng.integers(0, 4, 1024)
        numbers = rng.integers(0, 3, fired.sum())
        self.all = FiredMechanisms(*(np.asarray(x, dtype=np.int64) for x in (
            np.cumsum([0, *fired]), rng.integers(0, 99, fired.sum()), np.cumsum([0, *numbers]),
            rng.integers(0, 7, numbers.sum()))))
        self.calls = []

    def __call__(self, first, shots, threads):
        self.calls.append((first, shots))
        return _fired_rows(self.all, first, first + shots)


def check(made, drawer, first, shots):
    for a, b in zip(made, _fired_rows(drawer.all, first, first + shots)):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_any_calls_give_the_lists_of_their_shots():
    rng = np.random.default_rng(1)
    for _ in range(300):
        drawers, kept, at = [Drawer(0), Drawer(1)], KeptLists(SIZE), [0, 0]
        for _ in range(30):
            s = int(rng.integers(0, 2)) if rng.random() < 0.2 else 0
            shots = int(rng.choice([0, 1, 1, 1, 2, 9, 63, 64, 65, 200, 400]))
            # Sometimes shots without lists before, or a step back.
            first = max(0, at[s] + int(rng.choice([0, 0, 0, 0, 1, 30, 100, -5])))
            if first + shots > 1024:
                break
            made = kept.lists(drawers[s], s, first, shots)
            check(made, drawers[s], first, shots)
            for x in made:
                x[...] = -1  # The caller's own arrays.
            at[s] = first + shots


def test_the_first_call_draws_its_own_shots_and_later_ones_grow():
    drawer, kept = Drawer(), KeptLists(SIZE)
    for first in range(3 * SIZE):
        check(kept.lists(drawer, 0, first, 1), drawer, first, 1)
    assert drawer.calls == [(0, 1), (1, 8), (9, 55), (64, 64), (128, 64)]


def test_a_large_call_draws_no_part_twice_and_few_shots_more():
    drawer, kept = Drawer(), KeptLists(SIZE)
    for first in (0, 100, 200):
        check(kept.lists(drawer, 0, first, 100), drawer, first, 100)
    assert drawer.calls == [(0, 100), (100, 156), (256, 64)]


@pytest.mark.parametrize("q", [2, 3, 6, 65537])
def test_lists_asked_for_in_the_middle_of_a_tile(q):
    """Calls with and without lists in turn: the rows and the lists are those of one call for all shots."""
    dem = small_model(q)
    for stream, lists in streams(dem, 4):
        whole, all_lists = EventStream(dem, 4), FiredLists(dem, stream.plan)
        det, obs, expected = whole.sample_fired(4000, all_lists)
        at = 0
        for n, shots in enumerate((5, 1, 1, 700, 1, 2, 1, 400, 64, 64, 1, 1, 1000, 1, 1300)):
            if n % 3 == 0:
                rows = stream.sample(shots)
            else:
                *rows, made = stream.sample_fired(shots, lists)
                assert_same(made, _fired_rows(expected, at, at + shots))
                assert_same(dem.apply_fired(made), rows)
            assert np.array_equal(rows[0], det[at:at + shots]) and np.array_equal(rows[1], obs[at:at + shots])
            at += shots


def test_one_set_of_lists_for_two_streams():
    dem = small_model(3)
    a, b = EventStream(dem, 1), EventStream(dem, 2)
    lists = FiredLists(dem, a.plan)
    for _ in range(40):
        for stream in (a, b):
            det, obs, made = stream.sample_fired(3, lists)
            assert_same(dem.apply_fired(made), (det, obs))


def test_threads_that_share_a_stream():
    dem = small_model(2)
    stream = EventStream(dem, 3)
    lists, wrong, seen = FiredLists(dem, stream.plan), [], []

    def run():
        for _ in range(300):
            det, obs, made = stream.sample_fired(1, lists)
            row = dem.apply_fired(made)
            if not (np.array_equal(row[0], det) and np.array_equal(row[1], obs)):
                wrong.append(det)
            seen.append(str(lists_of(made)))

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    whole = EventStream(dem, 3).sample_fired(1200, FiredLists(dem, stream.plan))[2]
    assert not wrong and sorted(seen) == sorted(str([x]) for x in lists_of(whole))
