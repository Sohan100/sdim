"""Changing the scalar types in a Pauli key invalidates a Python parameter snapshot."""

import numpy as np
import pytest

from sdim import Circuit, _backend, _frame_forward as forward
from sdim.program import _same_value


@pytest.mark.parametrize("key", [(True, 0), (1, False), (1., 0), (1, 0.), (np.int64(1), 0)])
def test_equal_keys_still_have_to_match_coordinate_types(key):
    first = {"pauli_probs": {(1, 0): .5}}
    other = {"pauli_probs": {key: .5}}
    assert first == other
    assert not _same_value(first, other)
    assert not _same_value(other, first)
    assert _same_value(first, {"pauli_probs": {tuple([1, 0]): .5}})


@pytest.mark.parametrize("key", [(True, 0), (1., 0)])
def test_fallback_rechecks_invalid_replacement_of_a_pauli_key(key):
    table = {(1, 0): 1.}
    circuit = Circuit(1, 3)
    circuit.add_gate("N1", 0, pauli_probs=table)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    with _backend._without_native():
        snapshot = forward._snapshot([circuit])
        assert snapshot.same_circuits([circuit])
        table.clear()
        table[key] = 1.
        assert not snapshot.same_circuits([circuit])
        with pytest.raises(ValueError):
            forward.kind_of({"pauli_probs": table}, False, 3)
        table.clear()
        table[1, 0] = 1.
        assert snapshot.same_circuits([circuit])


def test_custom_coordinate_tuples_are_reread():
    class Key(tuple):
        pass

    valid = {"pauli_probs": {Key((1, 0)): .25}}
    invalid = {"pauli_probs": {Key((True, 0)): .25}}
    assert valid == invalid
    assert not _same_value(valid, invalid)
    forward._known_table.cache_clear()
    assert forward.kind_of(valid, False, 3) == forward._new_table(valid, False, 3)
    with pytest.raises(ValueError):
        forward.kind_of(invalid, False, 3)
    assert forward._known_table.cache_info().currsize == 0
