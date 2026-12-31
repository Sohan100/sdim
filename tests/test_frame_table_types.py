"""Frame table memoization respects the types of keys and weights even when values compare equal."""

import numpy as np
import pytest

from sdim import _frame_forward as frame


@pytest.fixture
def known(monkeypatch):
    frame._known_table.cache_clear()
    reader = frame._new_table
    reads = []

    def read(*args):
        reads.append(args)
        return reader(*args)

    monkeypatch.setattr(frame, "_new_table", read)
    try:
        yield reads
    finally:
        frame._known_table.cache_clear()


@pytest.mark.parametrize("two, key", [(False, (1, 0)), (True, (0, 1, 0, 1)), (False, (0, "*")), (True, ("*", 0, "*", 0))])
def test_stored_table_content_is_the_key(known, two, key):
    table = {key: .125}
    first = frame.kind_of({"pauli_probs": table}, two, 3)
    clone = {tuple(list(key)): float(".125")}
    assert frame.kind_of({"pauli_probs": clone}, two, 3) == first
    assert len(known) == 1
    table[key] = .375
    assert frame.kind_of({"pauli_probs": table}, two, 3) != first
    assert len(known) == 2


@pytest.mark.parametrize("key, p", [
    ((True, 0), 1.), ((1., 0), 1.), ((np.int64(1), 0), 1.), ((1, False), 1.),
    ((1, 0), True), ((1, 0), 1), ((1, 0), np.float64(1.)),
])
def test_nonstandard_entry_cannot_hit_standard_table(known, key, p):
    normal = {"pauli_probs": {(1, 0): 1.}}
    other = {"pauli_probs": {key: p}}
    assert normal == other

    def answer(params):
        try:
            return frame.kind_of(params, False, 2)
        except ValueError as exc:
            return str(exc)

    expected = answer(other)
    frame._known_table.cache_clear()
    known.clear()
    initial = answer(normal)
    assert answer(other) == expected
    assert answer(normal) == initial
    assert len(known) == 2


def test_mutating_type_in_one_of_several_items(known):
    table = {(0, "*"): .125, ("*", 0): .375, ("*", "*"): .25}
    params = {"pauli_probs": table}
    original = frame.kind_of(params, False, 5)
    table["*", 0] = np.float64(.375)
    assert frame.kind_of(params, False, 5) == original
    assert len(known) == 2
    table["*", 0] = True
    with pytest.raises(ValueError):
        frame.kind_of(params, False, 5)
    assert len(known) == 3
