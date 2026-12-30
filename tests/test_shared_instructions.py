"""Shallow copies share edits immediately. Internal readers can replace the instructions."""
import copy

import pytest

from sdim import Circuit, _backend
from sdim.circuit import operations_of
from sdim.dem import DetectorErrorModel


def _pair(q):
    original = Circuit(1, q)
    original.add_gate("RESET", 0)
    original.add_gate("N1", 0, prob=0.125, noise_channel="f")
    original.add_gate("M", 0)
    original.add_gate("DETECTOR", expr="rec[-1]")
    return original, copy.copy(original)


@pytest.mark.parametrize("reader", [operations_of, _backend.compile_operations])
@pytest.mark.parametrize("which", [0, 1])
def test_read_shared_list_after_edit(reader, which):
    pair = _pair(2)
    writer, other = pair[which], pair[1 - which]
    opened = writer.operations
    opened.pop()
    assert reader(other) is opened
    assert other.operations is opened


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("edit", ["append", "remove", "replace"])
def test_dem_after_shared_list_edit(q, merge, warm, edit):
    original, alias = _pair(q)
    build = DetectorErrorModel.from_circuit
    if warm:
        for _ in range(3):
            assert build(original, merge).num_detectors == 1
    opened = alias.operations
    if edit == "remove":
        opened.pop()
        count = 0
    elif edit == "replace":
        replacement = Circuit(1, q)
        replacement.add_gate("M", 0)
        opened[-1] = replacement.operations[0]
        count = 0
    else:
        alias.add_gate("DETECTOR", expr="rec[-1]", label="tail")
        count = 2
    for reader in (original, alias, original):
        assert build(reader, merge).num_detectors == count
    assert original.operations is opened


def test_shallow_copy_shares_before_either_reader_gets_the_list():
    original, other = _pair(2)
    shared = original.__dict__["operations"]
    assert type(shared) is list and other.__dict__["operations"] is shared
    other.operations = []
    assert original.operations is shared and other.operations is not shared


def test_copy_for_an_internal_reader_keeps_the_source_folded():
    from sdim.circuit import _copy_with_operations

    piece = Circuit(1, 2)
    for _ in range(80):
        piece.add_gate("X", 0)
    source = piece * 128
    store = source.__dict__["operations"]
    assert _backend.is_store(store) and store.folded
    fresh = []
    reader = _copy_with_operations(source, fresh)
    assert reader.operations is fresh
    reader.add_gate("M", 0)
    assert source.__dict__["operations"] is store and store.folded and store.made is None
    assert len(fresh) == 1


def test_internal_copy_keeps_the_replacement_store_lock_after_listing():
    from sdim.circuit import _copy_with_operations, _run_lock_of

    source = Circuit(1, 2)
    source.add_gate("M", 0)
    other = Circuit(1, 2)
    other.add_gate("X", 0)
    kept = operations_of(other)
    reader = _copy_with_operations(source, kept)
    assert reader.__dict__["operations"] is kept
    assert reader.operations[0].name == "X"
    assert _run_lock_of(reader) is kept.lock
    assert source.operations[0].name == "M"


def test_internal_copy_honors_a_subclass_hook():
    from sdim.circuit import _copy_with_operations

    class Recorded(Circuit):
        def __copy__(self):
            made = super().__copy__()
            made.called = True
            return made

    original = Recorded(1, 2)
    original.add_gate("M", 0)
    reader = _copy_with_operations(original, [])
    assert reader.called and not hasattr(original, "called")
    assert reader.operations == [] and len(original.operations) == 1


@pytest.mark.parametrize("merge", [False, True])
def test_replacement_preserves_length_but_changes_probability(merge):
    original, alias = _pair(2)
    build = DetectorErrorModel.from_circuit
    before = build(original, merge)
    replacement = Circuit(1, 2)
    replacement.add_gate("N1", 0, prob=0.25, noise_channel="f")
    alias.operations[1] = replacement.operations[0]
    after = build(original, merge)
    assert after.mechanisms[0].probability == build(alias, merge).mechanisms[0].probability
    assert after.mechanisms[0].probability != before.mechanisms[0].probability


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("merge", [False, True])
def test_observable_indices_after_shared_list_edit(indexed, merge):
    from sdim.stim_io import from_stim

    original = Circuit(1, 2)
    original.add_gate("M", 0)
    alias = copy.copy(original)
    opened = alias.operations
    if indexed:
        line = from_stim("M 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n").operations[-1]
        opened.extend([line, copy.copy(line)])
    else:
        for _ in range(2):
            alias.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    for reader in (original, alias, original):
        assert DetectorErrorModel.from_circuit(reader, merge).num_observables == (1 if indexed else 2)


@pytest.mark.parametrize("edit", ["append", "replace"])
def test_tableau_runner_after_shared_list_edit(edit):
    from sdim import Program
    from sdim.tableau.tableau_runner import TableauRunner

    original = Circuit(1, 2)
    original.add_gates("X", [0] * 128)
    original.add_gate("M", 0)
    program = Program(original)
    assert program.sample_measurements(2, method="tableau").tolist() == [[0], [0]]
    alias = copy.copy(original)
    if edit == "append":
        alias.operations.append(copy.copy(alias.operations[-1]))
        expected = [[0, 0]]
    else:
        other = Circuit(1, 2)
        other.add_gate("Z", 0)
        alias.operations[0] = other.operations[0]
        expected = [[1]]
    assert TableauRunner.kept_runner([original], program.initial_tableau) == (False, None)
    assert program.sample_measurements(1, method="tableau").tolist() == expected
