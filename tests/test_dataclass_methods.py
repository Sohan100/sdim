"""
Gate, GateData, CircuitInstruction, Circuit, sdim.program's DetectorResults, NoiseModel, _FrameRun,
_FramePlan and SimulationOptions and the classes of sdim.dem write out the methods that @dataclass made for them
(see sdim.gatedata._dataclass_repr): the same fields, signatures, reprs, comparisons and hash as a
class that @dataclass makes them for, on this Python.
"""

import copy
import dataclasses
import inspect
import pickle
import pprint
from typing import Optional

import numpy as np
import pytest

from sdim.circuit import Circuit, CircuitInstruction
from sdim.dem import (CompiledResponses, DetectorErrorModel, ErrorMechanism, GeneratorLineModel, NoiseLocation, PauliTable,
                      _MixedPauliTable)
from sdim.fault_count import FaultCountEstimate
from sdim.gatedata import Gate, GateData
from sdim.program import DetectorResults, NoiseModel, SimulationOptions, _FramePlan, _FrameRun

PROGRAM_CLASSES = [DetectorResults, NoiseModel, _FrameRun, _FramePlan, SimulationOptions]


def _reference(cls):
    """A plain @dataclass with the fields of cls (names, types and defaults), named like it."""
    namespace = {"__annotations__": {}, "__qualname__": cls.__qualname__, "__module__": cls.__module__}
    for field in dataclasses.fields(cls):
        namespace["__annotations__"][field.name] = field.type
        if field.default is not dataclasses.MISSING:
            namespace[field.name] = field.default
    return dataclasses.dataclass(type(cls.__name__, (), namespace))


def _copy_fields(obj, cls):
    """An instance of cls (made without __init__) with the fields of obj."""
    other = object.__new__(cls)
    for field in dataclasses.fields(obj):
        object.__setattr__(other, field.name, getattr(obj, field.name))
    return other


@pytest.mark.parametrize("cls", [Gate, GateData, CircuitInstruction, Circuit] + PROGRAM_CLASSES)
def test_the_classes_are_dataclasses_with_the_made_signature_and_hash(cls):
    reference = _reference(cls)
    assert dataclasses.is_dataclass(cls)
    assert [(f.name, f.type, f.default) for f in dataclasses.fields(cls)] == \
        [(f.name, f.type, f.default) for f in dataclasses.fields(reference)]
    assert cls.__match_args__ == reference.__match_args__
    assert cls.__hash__ is None
    if cls is not GateData:      # GateData has its own __init__
        assert inspect.signature(cls.__init__) == inspect.signature(reference.__init__)
        assert cls.__init__.__annotations__ == reference.__init__.__annotations__
        assert cls.__init__.__qualname__ == f"{cls.__qualname__}.__init__"
    assert cls.__repr__.__qualname__ == f"{cls.__qualname__}.__repr__"
    assert cls.__eq__.__qualname__ == f"{cls.__qualname__}.__eq__"


def _samples():
    data = GateData(3)
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 1, prob=0.25)
    circuit.add_gate("M", [0, 1])
    other = Circuit(2, 3)
    other.add_gate("H", 1)
    gates = [Gate("X", 1, 1), Gate("N1", 1, 17, {"prob": 0.0}), Gate("X", 1, 2), Gate("Y", 2, 1, None)]
    instructions = [CircuitInstruction(data, "H", 0), CircuitInstruction(data, "CNOT", 0, 1),
                    CircuitInstruction(data, "N1", 1, params={"prob": float("nan")}),
                    CircuitInstruction(data, "H", 1)]
    return [gates, [data, GateData(3), GateData(5)], instructions, [circuit, other, Circuit(2, 3), Circuit(3)]]


def test_reprs_and_comparisons_are_those_of_made_dataclasses():
    for group in _samples():
        cls = type(group[0])
        reference = _reference(cls)
        for a in group:
            ra = _copy_fields(a, reference)
            assert repr(a) == repr(ra)
            assert (a == 3) == (ra == 3) and (a != "x") == (ra != "x")
            for b in group:
                rb = _copy_fields(b, reference)
                assert (a == b) == (ra == rb), (a, b)
                assert (a != b) == (ra != rb), (a, b)
            assert a.__eq__(object()) is NotImplemented


def test_a_recursive_repr_shows_dots():
    gate = Gate("X", 1, 1)
    gate.defaults = {"self": gate}
    reference = _copy_fields(gate, _reference(Gate))
    reference.defaults = {"self": reference}
    assert repr(gate) == repr(reference) == "Gate(name='X', arg_count=1, gate_id=1, defaults={'self': ...})"


def test_replace_and_asdict_work_as_before():
    gate = Gate("X", 1, 1, {"a": 1})
    assert dataclasses.replace(gate, gate_id=4) == Gate("X", 1, 4, {"a": 1})
    assert dataclasses.asdict(gate) == {"name": "X", "arg_count": 1, "gate_id": 1, "defaults": {"a": 1}}
    instruction = CircuitInstruction(GateData(2), "CNOT", 0, 1)
    assert dataclasses.replace(instruction, target_index=2).target_index == 2
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    copy = dataclasses.replace(circuit, num_qudits=3)
    assert copy.num_qudits == 3 and copy.dimension == 3 and len(copy.operations) == 1


@pytest.mark.parametrize("cls", PROGRAM_CLASSES)
def test_program_classes_repr_and_compare_as_made_dataclasses(cls):
    reference = _reference(cls)
    names = [f.name for f in dataclasses.fields(cls)]
    values = [list(range(len(names))), [str(i) for i in range(len(names))], [None] * len(names),
              list(range(len(names) - 1)) + [7]]
    objects = [cls(*v) for v in values]
    references = [reference(*v) for v in values]
    for a, ra in zip(objects, references):
        assert repr(a) == repr(ra)
        for b, rb in zip(objects, references):
            assert (a == b) == (ra == rb) and (a != b) == (rb != ra)
        assert a.__eq__(object()) is NotImplemented
    if cls is SimulationOptions:
        assert repr(SimulationOptions()) == repr(reference())


MODEL_CLASSES = [PauliTable, ErrorMechanism, DetectorErrorModel, NoiseLocation, CompiledResponses, GeneratorLineModel,
                 FaultCountEstimate]


def _made(cls):
    """What @dataclass makes of the fields of a class of sdim.dem, which can have a default_factory and be frozen."""
    fields = [(f.name, f.type, dataclasses.field(default=f.default, default_factory=f.default_factory))
              for f in dataclasses.fields(cls)]
    frozen = cls is PauliTable
    made = dataclasses.make_dataclass(cls.__name__, fields, frozen=frozen, eq=not frozen)
    made.__qualname__ = cls.__qualname__
    return made


@pytest.mark.parametrize("cls", MODEL_CLASSES)
def test_the_classes_of_error_models_are_dataclasses(cls):
    made, params = _made(cls), cls.__dataclass_params__
    assert [str(p) for p in inspect.signature(cls.__init__).parameters.values()] == \
        [str(p) for p in inspect.signature(made.__init__).parameters.values()]
    assert cls.__match_args__ == made.__match_args__
    assert repr(params) == repr(made.__dataclass_params__)
    assert (cls.__hash__ is None) == (cls is not PauliTable)
    # A default stays an attribute of the class, and a field with a factory has none.
    for f in dataclasses.fields(made):
        if f.default is not dataclasses.MISSING:
            assert getattr(cls, f.name) == f.default, f.name
    if hasattr(cls, "__replace__"):
        assert cls.__replace__ is not None


def test_mechanisms_repr_and_compare_as_made_dataclasses():
    made, nan = _made(ErrorMechanism), float("nan")
    table = PauliTable(2, [[1, 0]], [0.25])
    values = [(0.5, [{0: 1}]), (0.5, [{0: 1}], "N1"), (0.25, [{0: 1}, {}], "a", table), (nan, []), (nan, [], "x"),
              (0.25, [{0: 1}, {}], "a", PauliTable(2, [[1, 0]], [0.25])), (0.5, [np.arange(1)])]
    ours, theirs = [ErrorMechanism(*v) for v in values], [made(*v) for v in values]
    for a, ra in zip(ours, theirs):
        assert repr(a) == repr(ra) and a.__eq__(object()) is NotImplemented
        for b, rb in zip(ours, theirs):
            assert (a == b) == (ra == rb) and (a != b) == (ra != rb)
    wide = ErrorMechanism(0.5, [{k: 1 for k in range(9)}] * 3, "N1[d]@7:q3" * 9)
    text = pprint.pformat(wide, width=60)
    assert text == pprint.pformat(made(wide.probability, wide.generators, wide.source), width=60) and "\n" in text
    match ours[2]:
        case ErrorMechanism(p, generators, source, found):
            assert (p, generators, source) == (0.25, [{0: 1}, {}], "a") and found is table


def test_noise_locations_repr_and_compare_as_made_dataclasses():
    made = _made(NoiseLocation)
    first = [3, 9, (0, 1), "d", 0.1, 0.05, [{0: 1}], "N1", None]
    values = [first] + [first[:k] + ["other"] + first[k + 1:] for k in range(9)] + [first[:4] + [float("nan")] + first[5:]]
    ours, theirs = [NoiseLocation(*v) for v in values], [made(*v) for v in values]
    for a, ra in zip(ours, theirs):
        assert repr(a) == repr(ra) and a.__eq__(object()) is NotImplemented
        assert pprint.pformat(a, width=60) == pprint.pformat(ra, width=60)
        assert a.__repr__.__func__.__qualname__ == "NoiseLocation.__repr__"
        for b, rb in zip(ours, theirs):
            assert (a == b) == (ra == rb) and (a != b) == (ra != rb)
    a, ra = ours[0], theirs[0]
    a.responses, ra.responses = [a], [ra]
    assert repr(a) == repr(ra) and "..." in repr(a)


def test_estimates_repr_and_compare_as_made_dataclasses():
    made = _made(FaultCountEstimate)
    values = [(1, *range(11)), (1, *range(11), None, 0.5), (1, *range(10), float("nan")), (2, *range(11), [3])]
    ours, theirs = [FaultCountEstimate(*v) for v in values], [made(*v) for v in values]
    for a, ra in zip(ours, theirs):
        assert repr(a) == repr(ra) and a.__eq__(object()) is NotImplemented and vars(a) == vars(ra)
        for b, rb in zip(ours, theirs):
            assert (a == b) == (ra == rb) and (a != b) == (ra != rb)
    assert pickle.loads(pickle.dumps(ours[0])) == ours[0] == dataclasses.replace(ours[1], kept_probability=1.0)


def test_models_have_lists_of_their_own_and_copy_and_pickle():
    a, b = DetectorErrorModel(3, 1), DetectorErrorModel(3, 1)
    a.mechanisms.append(ErrorMechanism(0.5, [{0: 1}]))
    assert b.mechanisms == [] and a != b and a.detector_labels == [""]
    lines = GeneratorLineModel(3, 1, mechanisms=[ErrorMechanism(0.5, [{0: 1}])], line_mechanism=[0])
    assert GeneratorLineModel(3).line_mechanism == [] and lines != a
    for model in (a, lines):
        for twin in (copy.copy(model), copy.deepcopy(model), pickle.loads(pickle.dumps(model)), dataclasses.replace(model)):
            assert type(twin) is type(model) and twin == model and repr(twin) == repr(model)
        assert dataclasses.asdict(model)["mechanisms"][0]["generators"] == [{0: 1}]

    @dataclasses.dataclass
    class Named(DetectorErrorModel):
        name: str = "n"

    assert Named(3, name="m").name == "m" and Named(3).mechanisms == []


@pytest.mark.parametrize("cls", [PauliTable, _MixedPauliTable])
def test_a_table_is_frozen(cls):
    table, made = cls(2, [[1, 0]], [0.25]), _made(PauliTable)(2, [[1, 0]], [0.25])
    for change in (lambda t: setattr(t, "num_coords", 4), lambda t: delattr(t, "num_coords")):
        with pytest.raises(dataclasses.FrozenInstanceError) as ours:
            change(table)
        with pytest.raises(dataclasses.FrozenInstanceError) as theirs:
            change(made)
        assert str(ours.value) == str(theirs.value)
    if cls is PauliTable:
        with pytest.raises(dataclasses.FrozenInstanceError, match="cannot assign to field 'other'"):
            table.other = 1
    else:       # as a class below a frozen one that is no dataclass itself
        table.other = 1
        del table.other
    twins = [copy.copy(table), copy.deepcopy(table), pickle.loads(pickle.dumps(table))]
    if cls is PauliTable:
        twins.append(dataclasses.replace(table))
    assert all(twin == table and hash(twin) == hash(table) for twin in twins)
