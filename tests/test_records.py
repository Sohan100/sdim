"""
The classes that sdim loads at its start are dataclasses without `@dataclass` (see sdim._records).
Each is compared here with a dataclass made from the same fields, written out below as the class
declared them, in everything a user can see.
"""

import copy
import dataclasses
import inspect
import pickle
import pprint
import subprocess
import sys
from typing import Optional

import numpy as np
import pytest

from sdim.circuit import Circuit, CircuitInstruction
from sdim.gatedata import Gate, GateData
from sdim.program import DetectorData, DetectorResults, NoiseModel, SimulationOptions, _FramePlan, _FrameRun
from sdim.stim_io import StimInfo
from sdim.tableau.dataclasses import MeasurementResult, Tableau
from sdim.tableau.tableau_composite import WeylTableau
from sdim.tableau.tableau_prime import ExtendedTableau

_NONE = dataclasses.MISSING
_ARRAY = Optional[np.ndarray]
_TABLEAU = [("num_qudits", int, 1), ("dimension", int, 2), ("phase_vector", _ARRAY, None),
            ("z_block", _ARRAY, None), ("x_block", _ARRAY, None)]

# class -> (the arguments of its @dataclass, its fields). sdim.program has postponed annotations,
# so its fields' types are the source text.
_SPECS = {
    Gate: (dict(init=False, repr=False, eq=False),
           [("name", str, _NONE), ("arg_count", int, _NONE), ("gate_id", int, _NONE),
            ("defaults", Optional[dict], None)]),
    GateData: (dict(repr=False, eq=False),
               [("gateMap", dict, _NONE), ("aliasMap", dict, _NONE), ("num_gates", int, 0), ("dimension", int, 2)]),
    CircuitInstruction: (dict(init=False, repr=False, eq=False),
                         [("gate_data", GateData, _NONE), ("gate_name", str, _NONE), ("qudit_index", int, None),
                          ("target_index", int, None), ("gate_id", int, None), ("name", str, None),
                          ("params", Optional[dict], None)]),
    Circuit: (dict(init=False, repr=False, eq=False),
              [("num_qudits", int, _NONE), ("dimension", int, 2), ("operations", list, None),
               ("gate_data", GateData, None)]),
    Tableau: ({}, _TABLEAU),
    MeasurementResult: ({}, [("qudit_index", int, _NONE), ("deterministic", bool, _NONE),
                             ("measurement_value", int, _NONE), ("stabilizer_tableau", Optional[Tableau], None)]),
    WeylTableau: (dict(eq=False), _TABLEAU + [("exact", bool, False)]),
    ExtendedTableau: (dict(eq=False), _TABLEAU + [("destab_phase_vector", _ARRAY, None),
                                                  ("destab_z_block", _ARRAY, None),
                                                  ("destab_x_block", _ARRAY, None)]),
    DetectorData: ({}, [("detector_data", "np.ndarray | None", None), ("detector_functions", "list", None),
                        ("total_measurements", "int", 1), ("num_detector_events", "int", 0),
                        ("num_logical_operators", "int", 0)]),
    DetectorResults: (dict(init=False, repr=False, eq=False),
                      [("detection_events", "np.ndarray", None), ("logical_operator_shifts", "np.ndarray", None)]),
    NoiseModel: (dict(init=False, repr=False, eq=False),
                 [(n, "np.ndarray", _NONE) for n in ("kind", "mode", "log_q", "cdf_offset", "cdf_data")]
                 + [(n, "np.ndarray | None", None) for n in ("table_offset", "table_size", "table_cdf",
                                                             "table_exponents", "table_probs")]),
    _FrameRun: (dict(init=False, repr=False, eq=False),
                [("records", "np.ndarray", _NONE), ("record_qudit", "np.ndarray", _NONE),
                 ("record_round", "np.ndarray", _NONE), ("detector_results", "DetectorResults", _NONE)]),
    _FramePlan: (dict(init=False, repr=False, eq=False),
                 [(n, "int", _NONE) for n in ("dimension", "n_qudits", "shots")]
                 + [(n, "np.ndarray", _NONE) for n in ("gate_ids", "op", "qa", "qb", "pa", "pb", "zf", "z_live0",
                                                       "record_ops", "record_qudit", "record_round",
                                                       "measurement_rows", "noise_ops")]),
    SimulationOptions: (dict(init=False, repr=False, eq=False),
                        [("shots", "int", 1)] + [(n, "bool", False) for n in (
                            "show_measurement", "record_tableau", "force_tableau", "verbose", "show_gate", "exact",
                            "raw_detector_output")]),
    StimInfo: ({}, [("num_qubits", "int", 0), ("ancilla", "int | None", None)]
               + [(n, kind, dataclasses.field(default_factory=factory)) for n, kind, factory in (
                   ("qubit_coords", "dict", dict), ("detector_coords", "list", list),
                   ("output_qubits", "dict", dict), ("decisions", "dict", dict))]
               + [(n, "int", 0) for n in ("num_measurements", "num_detectors", "num_observables")]),
}
_ALL = list(_SPECS)
# The arguments with which @dataclass would make every method of a class of the same fields.
_MADE_METHODS = {cls: dict(flags, init=True, repr=True, eq=True) for cls, (flags, _) in _SPECS.items()}


def _reference(cls, flags=None):
    """A dataclass with the fields of the spec of cls, named like it, with a generated repr and eq."""
    declared, spec = _SPECS[cls]
    namespace = {"__module__": cls.__module__, "__qualname__": cls.__qualname__,
                 "__annotations__": {name: kind for name, kind, _ in spec}}
    namespace.update((name, default) for name, _, default in spec if default is not _NONE)
    return dataclasses.dataclass(**(declared if flags is None else flags))(type(cls.__name__, (), namespace))


def _field(f):
    return (f.name, f.type, f.default, f.default_factory, f.init, f.repr, f.compare, f.hash, f.kw_only,
            f._field_type, dict(f.metadata))


@pytest.mark.parametrize("cls", _ALL)
def test_dataclasses_sees_the_same_class(cls):
    reference = _reference(cls)
    assert dataclasses.is_dataclass(cls)
    assert [_field(f) for f in dataclasses.fields(cls)] == [_field(f) for f in dataclasses.fields(reference)]
    assert list(cls.__dataclass_fields__) == list(reference.__dataclass_fields__)
    assert repr(cls.__dataclass_params__) == repr(reference.__dataclass_params__)
    assert cls.__match_args__ == reference.__match_args__
    assert cls.__hash__ is None
    if sys.version_info >= (3, 13):
        assert cls.__replace__ is reference.__replace__


@pytest.mark.parametrize("cls", [c for c in _ALL if c is not GateData])
def test_the_written_init_is_the_made_one(cls):
    made = _reference(cls, _MADE_METHODS[cls])
    # As text: the default that stands for a default_factory is our own object, shown as <factory>.
    assert str(inspect.signature(cls)) == str(inspect.signature(made))
    assert str(inspect.signature(cls.__init__)) == str(inspect.signature(made.__init__))
    assert cls.__init__.__annotations__ == made.__init__.__annotations__
    assert repr(cls.__init__.__defaults__) == repr(made.__init__.__defaults__)
    assert cls.__init__.__qualname__ == f"{cls.__qualname__}.__init__"


@pytest.mark.parametrize("cls", [DetectorData, DetectorResults, SimulationOptions])
def test_the_docstring_is_written_by_hand(cls):
    """`@dataclass` makes one of the signature, which says nothing about the class. It keeps one that a class has."""
    text = inspect.getdoc(cls)
    assert text and not text.startswith(f"{cls.__name__}(")
    assert text != _reference(cls, _MADE_METHODS[cls]).__doc__


def _fill(cls, names, values):
    obj = object.__new__(cls)
    for name, value in zip(names, values):
        setattr(obj, name, value)
    return obj


@pytest.mark.parametrize("cls", _ALL)
def test_repr_eq_pprint_asdict_astuple_as_made(cls):
    made = _reference(cls, _MADE_METHODS[cls])
    names = [name for name, _, _ in _SPECS[cls][1]]
    a, b = list(range(len(names))), ["x" * 40] * len(names)
    ours = [_fill(cls, names, v) for v in (a, a, b)]
    theirs = [_fill(made, names, v) for v in (a, a, b)]
    if cls is not MeasurementResult:      # It writes its own __repr__.
        for x, y in zip(ours, theirs):
            assert repr(x) == repr(y)
            assert pprint.pformat(x) == pprint.pformat(y) or cls in (
                Gate, GateData, CircuitInstruction, Circuit, DetectorResults, NoiseModel, _FrameRun, _FramePlan,
                SimulationOptions)
    if not issubclass(cls, Tableau):      # Tableau compares arrays entry by entry.
        for x, y in zip(ours, theirs):
            for u, v in zip(ours, theirs):
                assert (x == u) == (y == v) and (x != u) == (y != v)
    for x, y in zip(ours, theirs):
        assert dataclasses.asdict(x) == dataclasses.asdict(y)
        assert dataclasses.astuple(x) == dataclasses.astuple(y)
        with pytest.raises(TypeError, match="unhashable"):
            hash(x)


def _instances():
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", [0, 1])
    zeros = np.zeros(2, dtype=np.int64)
    return [Gate("X", 1, 1, {"a": 1}), GateData(3), circuit.operations[0], circuit, Tableau(2, 3),
            MeasurementResult(1, True, 2), WeylTableau(2, 4), ExtendedTableau(2, 3),
            DetectorData([(0, None, [1], False)], [], 2, 1, 0), DetectorResults(zeros, zeros),
            StimInfo(3, 3, {0: (1.0,)}), NoiseModel(*[zeros] * 5), _FrameRun(zeros, zeros, zeros, DetectorResults()),
            _FramePlan(2, 2, 1, *[zeros] * 13), SimulationOptions(shots=3)]


@pytest.mark.parametrize("obj", _instances(), ids=lambda obj: type(obj).__name__)
def test_copies_pickles_and_replace(obj):
    cls = type(obj)
    others = [copy.copy(obj), copy.deepcopy(obj), pickle.loads(pickle.dumps(obj))]
    if cls is GateData:      # Its own __init__ takes only the dimension, so replace never worked.
        with pytest.raises(TypeError):
            dataclasses.replace(obj)
    else:
        others.append(dataclasses.replace(obj))
        if sys.version_info >= (3, 13):
            assert repr(copy.replace(obj)) == repr(obj)
    for other in others:
        assert type(other) is cls
        assert repr(other) == repr(obj)
    with pytest.raises(TypeError):
        dataclasses.replace(obj, no_such_field=1)


@pytest.mark.parametrize("cls", _ALL)
def test_a_subclass_that_is_a_dataclass(cls):
    def subclass(base):
        namespace = {"__module__": __name__, "__annotations__": {"extra": int}, "extra": 7}
        return dataclasses.dataclass(type("Sub", (base,), namespace))

    ours, made = subclass(cls), subclass(_reference(cls, _MADE_METHODS[cls]))
    assert [_field(f) for f in dataclasses.fields(ours)] == [_field(f) for f in dataclasses.fields(made)]
    assert ours.__match_args__ == made.__match_args__
    assert inspect.signature(ours) == inspect.signature(made)
    assert ours.__hash__ is None and made.__hash__ is None
    with pytest.raises(TypeError, match="cannot inherit frozen dataclass from a non-frozen one"):
        dataclasses.dataclass(frozen=True)(type("Frozen", (cls,), {}))
    plain = type("Plain", (cls,), {})
    assert dataclasses.is_dataclass(plain) and dataclasses.fields(plain) == dataclasses.fields(cls)


def test_a_dataclass_subclass_of_a_tableau_compares_its_own_field():
    @dataclasses.dataclass(eq=False)
    class Named(Tableau):
        name: str = "a"

    assert Named(2, 3) == Named(2, 3) and Named(2, 3) != Named(2, 3, name="b")


def _run(code: str) -> str:
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_threads_that_ask_first_get_the_same_fields():
    _run("\n".join([
        "import sys, threading",
        "from sdim.tableau.tableau_prime import ExtendedTableau",
        "sys.setswitchinterval(1e-6)",
        "start = threading.Barrier(16)",
        "seen = []",
        "def ask():",
        "    start.wait()",
        "    import dataclasses",
        "    seen.append(tuple(map(id, dataclasses.fields(ExtendedTableau))))",
        "threads = [threading.Thread(target=ask) for _ in range(16)]",
        "for t in threads: t.start()",
        "for t in threads: t.join()",
        "assert len(seen) == 16 and len(set(seen)) == 1, seen",
    ]))


def test_an_interrupt_while_the_fields_are_made_leaves_the_next_ask_working():
    _run("\n".join([
        "import sys",
        "from sdim.tableau.dataclasses import MeasurementResult",
        "class Stop:",
        "    def find_spec(self, name, path=None, target=None):",
        "        if name == 'dataclasses':",
        "            raise KeyboardInterrupt",
        "sys.modules.pop('dataclasses', None)",
        "sys.meta_path.insert(0, Stop())",
        "try:",
        "    MeasurementResult.__dataclass_fields__",
        "except KeyboardInterrupt:",
        "    pass",
        "else:",
        "    raise AssertionError('not interrupted')",
        "del sys.meta_path[0]",
        "assert list(MeasurementResult.__dataclass_fields__)[0] == 'qudit_index'",
    ]))


def test_each_stim_info_gets_its_own_containers():
    first, second = StimInfo(), StimInfo()
    for name in ("qubit_coords", "detector_coords", "output_qubits", "decisions"):
        assert getattr(first, name) is not getattr(second, name)
        assert name not in StimInfo.__dict__      # as dataclass leaves a field with a default_factory
