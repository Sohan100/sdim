from . import gatedata
from .gatedata import (IDENTITY_ERROR_IDS, IDENTITY_ERRORS, OBSERVABLE_PART, SWEEP, GateData, NON_CLIFFORD_GATES, MAGIC_ONLY_CLIFFORD_GATES, PAULI_PRODUCT_GATES, FEEDBACK_PAULIS,
                       FEEDBACK_PAULI_NAMES, FEEDBACK_GATE_OF_PAULI, _check_t_dimension, _GET_GATE_ID, _GET_GATE_NAME,
                       parse_pauli_product)
from . import _ancilla
from ._gc import while_paused
from ._locks import FORKING as _FORKING, LOADING as _LOADING, let_fork as _let_fork, under_lock as _under_lock
from ._records import _as_dataclass, _dataclass_eq, _dataclass_repr
from .pauli_channel import _LazyPattern, _is_bool, _numpy_type, _reuse_or_canonical
from typing import Union, Optional, List
from contextlib import contextmanager
from functools import wraps
from itertools import accumulate, chain, compress, repeat, starmap, takewhile, tee
from array import array
from bisect import bisect_right
from _thread import RLock, get_ident
from time import monotonic as _monotonic, sleep as _sleep
import gc
import math
import os
import re
import struct as _struct
import sys
import copy
import operator

_ancilla._circuit = sys.modules[__name__]

# Keyword parameters accepted by gates that take any.  Catches typos such as probability=0.1,
# which would otherwise be stored silently while the default prob is used.
_GATE_PARAMS = {
    "N1": {"noise_channel", "prob", "pauli_probs"},
    "N2": {"prob", "prob_dist", "pauli_probs"},
    "MUL": {"a", "scalar"},
    "CCZ": {"qudits"},
    "TPP": {"pauli"},
    "TPP_INV": {"pauli"},
    "SPP": {"pauli"},
    "SPP_INV": {"pauli"},
    "FEEDBACK": {"rec", "pauli"},
    "OUTPUT_QUBITS": {"name", "qudits"},
    "DECISION": {"index", "rec"},
    "PAULI_EXPECTATION": {"index", "pauli", "expr"},
    "I_ERROR": {"qudits", "args"},
    "II_ERROR": {"qudits", "args"},
    "SWEEP": {"index", "pauli"},
}
# The gates that only sdim.magic runs (see sdim.gatedata): their checks read the dimension or
# their parameters, so add_gate never remembers their calls (see _remember_call).
_MAGIC_GATES = frozenset(NON_CLIFFORD_GATES + MAGIC_ONLY_CLIFFORD_GATES)
# OUTPUT_QUBITS, DECISION and PAULI_EXPECTATION: annotations with parameters that every simulator skips.
_SKIPPED_ANNOTATIONS = frozenset(("OUTPUT_QUBITS", "DECISION", "PAULI_EXPECTATION", *IDENTITY_ERRORS))
# A measurement record as a control: rec[k], with k >= 0 the record k and k < 0 counting back
# from the records before the gate, as in a DETECTOR expression.
_RECORD = _LazyPattern(globals(), "_RECORD", r"\s*rec\s*\[\s*([+-]?\s*[0-9]+)\s*\]\s*")


def _identity_error(name: str, qudits, args, n: int) -> dict:
    """
    The parameters of an I_ERROR or II_ERROR on n qudits, with the checks of Stim: qudits of the circuit,
    pairs of two different ones for II_ERROR, and any number of probabilities that add up to 1 at most.

    Raises:
        ValueError: For anything else.
    """
    try:
        numbers = tuple(map(float, args))
        qudits = tuple(map(operator.index, qudits))
    except TypeError:
        raise ValueError(f"{name} takes qudit indices and probabilities, not {qudits!r} and {args!r}.") from None
    if any(not -n <= q < n for q in qudits):
        raise ValueError(f"{name} qudits must be qudits of the circuit's {n} qudits, not {qudits}.")
    qudits = tuple(q + n if q < 0 else q for q in qudits)
    if name == "II_ERROR" and (len(qudits) % 2 or any(a == b for a, b in zip(qudits[::2], qudits[1::2]))):
        raise ValueError(f"II_ERROR acts on pairs of two different qudits, not {qudits}.")
    if any(not 0 <= p <= 1 for p in numbers) or sum(numbers) > 1 + 1e-7:
        raise ValueError(f"{name} takes probabilities that add up to 1 at most, not {numbers}.")
    return {"qudits": qudits, "args": numbers}


def _record_index(text: str):
    """The k of a control or target written rec[k], or None for any other text."""
    match = _RECORD.fullmatch(text)
    return None if match is None else int(match.group(1).replace(" ", ""))


def _magic_instruction_text(gate_id, qudit, target, params):
    """
    How str(Circuit) writes an instruction of CCZ, TPP, TPP_INV, SPP, SPP_INV or FEEDBACK, whose
    qudits are in their parameters: the id, then the three qudits of a CCZ, the Pauli product of a
    TPP or SPP, or the qudit and rec[k] of a FEEDBACK.  None for every other gate, whose line is
    "id qudit target" as it has always been.
    """
    if gate_id == 27 and type(params) is dict and "qudits" in params:
        return f"{gate_id} " + " ".join(str(q) for q in params["qudits"])
    if 29 <= gate_id <= 32 and type(params) is dict and "pauli" in params:
        return f"{gate_id} {params['pauli']}"
    if gate_id == 33 and type(params) is dict and "rec" in params:
        return f"{gate_id} {qudit} rec[{params['rec']}]"
    if gate_id == 34 and type(params) is dict and "qudits" in params:
        return f"{gate_id} {params['name']} " + " ".join(str(q) for q in params["qudits"])
    if gate_id == 35 and type(params) is dict and "rec" in params:
        return f"{gate_id} {params['index']} rec[{params['rec']}]"
    if gate_id == 40 and type(params) is dict and "pauli" in params:
        return f"{gate_id} {params['index']} {params['pauli']} {params['expr']}".rstrip()
    if gate_id in IDENTITY_ERROR_IDS and type(params) is dict and "qudits" in params:
        return f"{gate_id} " + " ".join(str(q) for q in params["qudits"])
    return None

_index = operator.index


def _qudit_list(qudits, name: str, _index=operator.index):
    """
    The control or target argument of add_gate (one qudit index, or an iterable of them, but
    not None) as a list of Python ints.

    NumPy integers become Python ints: the simulators' index arithmetic overflows an int8 index
    on 128 or more qudits, and turns a uint64 one into a float under NumPy 1.x.

    Raises:
        ValueError: If a list holds None.
        TypeError: If an index is not an integer.
    """
    if type(qudits) is not list:
        # A single qudit index.  NumPy integers come from indexing arrays and from random generators.
        integer = _numpy_type("integer")
        if isinstance(qudits, int) or integer is not None and isinstance(qudits, integer):
            return [_index(qudits)]
        # An iterator can only be read once, and the check below reads the entries again.
        qudits = list(qudits)
    try:
        # add_gate("M", [q]) is common enough for its own case.
        return [_index(qudits[0])] if len(qudits) == 1 else [*map(_index, qudits)]
    except TypeError:
        # Stored as is, None was later read as the last qudit.  (`None in qudits` compares with ==,
        # which raises for a NumPy array entry.)
        if any(q is None for q in qudits):
            raise ValueError(f"The {name} list holds None; give a qudit index for each entry.") from None
        raise


def _bulk_qudit_list(qudits, name: str):
    """
    The control or target argument of add_gates as a list of Python ints, or None for None.

    A one-dimensional NumPy integer array is converted in one step.  Everything else goes through
    _qudit_list, so the result and the errors are those of add_gate.

    Raises:
        ValueError: If a list holds None.
        TypeError: If an index is not an integer.
    """
    if qudits is None:
        return None
    kind = type(qudits)
    if kind is int:
        return [qudits]
    if kind is list:
        try:
            return [*map(_index, qudits)]
        except TypeError:
            pass                # _qudit_list raises the error, outside this block
        return _qudit_list(qudits, name)
    ndarray = _numpy_type("ndarray")
    if ndarray is not None and isinstance(qudits, ndarray) and qudits.ndim == 1 and qudits.dtype.kind in "iu":
        return qudits.tolist()
    return _qudit_list(qudits, name)


def _exact_array_qudit_list(qudits, name: str):
    """
    The control or target argument of add_gate (not an int, a list or None) as a list of Python
    ints.

    A one-dimensional integer array of type numpy.ndarray itself is converted in one step.  Its
    subclasses (masked arrays, ...) and everything else go through _qudit_list, entry by entry, so
    the result and the errors are those of _qudit_list.

    Raises:
        ValueError: If a list holds None.
        TypeError: If an index is not an integer.
    """
    if type(qudits) is _numpy_type("ndarray") and qudits.ndim == 1 and qudits.dtype.kind in "iu":
        return qudits.tolist()
    return _qudit_list(qudits, name)


# What Circuit._check_gate made of the add_gate and add_gates calls seen so far, in any circuit
# (see _known_call and _remember_call).  The key is (gate name, control is None, target is None,
# parameter names...), and the entry (upper-case name, primary name, gate id, gate table's name,
# arg count, the tuples of parameter values that passed or None).  The gate table's name is not
# used: get_gate_name is asked again, as a table may give two gates one id.
_KNOWN_CALLS = {}
_KNOWN_LIMIT = 4096
# The types of the N1 and N2 parameter values remembered: _check_gate reads them with == and
# float(), which these types answer the same way for equal values, whatever their types.
_KNOWN_VALUE_TYPES = frozenset((str, int, float, bool))
# In place of the values of an entry for N1 or N2 given pauli_probs alone (see _known_call): a
# string, told from a set and None by its type, here and in native/src/circuit_append.cpp.
_PAULI_PROBS = "pauli_probs"



def _first_append_known(*args):
    """
    _append_known until the extension has been looked up: puts the C++ version of the known-call path
    (sdim._native.append_known, see native/src/circuit_append.cpp) or _no_append_known in _append_known,
    and runs it.  After an error that can pass (see sdim._extension) it stays there for a later call, and
    this one goes the Python way.  `import sdim` does not load the extension.
    """
    _load_store()
    return False if _append_known is _first_append_known else _append_known(*args)


def _load_store() -> bool:
    """Looks up sdim._native for the store if that is still open.  Whether the store uses it."""
    global _append_known
    if _append_known is _first_append_known:
        from . import _extension
        native = _extension.load()
        if native:
            try:
                native.circuit_append_configure(_KNOWN_CALLS, GateData, Circuit, _OperationStore, globals(),
                                                _GET_GATE_NAME, _GET_GATE_ID)
                found = native.append_known
                native.store_configure(_EMPTY)
                _NATIVE_STORE[0] = native
                _append_known = found
            except AttributeError:          # an extension of another version
                _append_known = _no_append_known
        elif native is False:
            _append_known = _no_append_known
    return _NATIVE_STORE[0] is not None


def _native_store():
    """
    sdim._native if the stores use it, or None.  All code but _load_store asks here.  Reading a text leaves the C++ side of the
    stores to the first call that needs it, which is set up here if the extension is there.  This loads no module,
    so it may be called while a lock is held.
    """
    if _append_known is _first_append_known:        # _load_store changes it last
        extension = sys.modules.get("sdim._extension")
        if extension is not None and extension.loaded():
            _load_store()
    return _NATIVE_STORE[0]


def _no_append_known(circuit, gate_name, control, target, kwargs) -> bool:
    return False


# append_known(circuit, gate_name, control, target, kwargs): appends to circuit (a Circuit whose
# operations are an open _OperationStore, with _make_instructions unchanged) the row of a call
# that _known_call accepts, with qudits given as ints or non-empty lists of ints, exactly as the
# Python path does, and returns True; returns False, having changed nothing, for any other call.
# The C++ version when the extension is loaded, _no_append_known otherwise.
_append_known = _first_append_known


def _lookups_replaced(gate_data):
    """
    Whether get_gate_id or get_gate_name of this GateData is not sdim.gatedata's: replaced on
    GateData or set on the table.  daa2041 asked both once per instruction (in
    CircuitInstruction.__post_init__), so add_gate then makes the instructions one by one, as it
    does for a subclass of GateData.
    """
    return (GateData.get_gate_id is not _GET_GATE_ID or GateData.get_gate_name is not _GET_GATE_NAME
            or "get_gate_id" in gate_data.__dict__ or "get_gate_name" in gate_data.__dict__)


def _known_call(gate_data, key, kwargs, dimension):
    """
    What _check_gate and the lookups after it give for a call with this key (whose first item is
    the gate name) and kwargs on this gate table, if _KNOWN_CALLS holds the call: the parameters
    (kwargs with the gate's defaults filled in as _check_gate fills them), the gate name in upper
    case, the gate id and the gate table's name of the gate.  None for a call to check in full,
    kwargs then unchanged.

    An entry holds when the gate table still resolves the name to the same gate (alias, id, arg
    count and name) with sdim.gatedata's get_gate_id and get_gate_name (one replaced on GateData or
    on the table is asked by the full path, for every instruction: see _lookups_replaced), and, for N1 and N2, whose checks read the
    parameter values, when a call with equal values (of the types in _KNOWN_VALUE_TYPES) has
    passed.  _check_gate looks at nothing
    else: the other gates' checks read only the names of the parameters, and the key holds those.
    An N1 or N2 call with pauli_probs alone (_PAULI_PROBS in place of the values) stores what
    _reuse_or_canonical makes of a dict given there at the circuit's dimension, as _check_gate
    does, which raises its errors.
    The objects returned are those the full path gives, so that pickles are equal: a new
    upper-case string, the gate's own id, and the name from get_gate_name (the key of the first
    gate of the table with the id).
    """
    entry = _KNOWN_CALLS.get(key)
    if entry is None or type(gate_data) is not GateData or _lookups_replaced(gate_data):
        return None
    upper, primary, gate_id, name, arg_count, values = entry
    gate_map = gate_data.gateMap
    gate = gate_map.get(primary)
    if (gate is None or gate.gate_id != gate_id or gate.arg_count != arg_count
            or gate_data.aliasMap.get(upper, upper) != primary or (upper != primary and upper in gate_map)):
        return None
    if type(values) is str:
        pauli_probs = kwargs.get("pauli_probs")
        if len(kwargs) != 1 or type(pauli_probs) is not dict:
            return None
        kwargs["pauli_probs"] = _reuse_or_canonical(pauli_probs, dimension, arg_count, f"{primary} pauli_probs")
        return kwargs, key[0].upper(), gate.gate_id, gate_data.get_gate_name(gate.gate_id)
    defaults = gate.defaults
    if values is not None:
        params = kwargs
        if defaults:
            for item in defaults:
                if item not in params:
                    if params is kwargs:
                        params = kwargs.copy()
                    params[item] = defaults[item]
        given = (*params.values(),)
        try:
            if given not in values:
                return None
        except TypeError:
            return None
        for value in given:
            if type(value) not in _KNOWN_VALUE_TYPES:
                return None
        return params, key[0].upper(), gate.gate_id, gate_data.get_gate_name(gate.gate_id)
    if defaults:
        for item, value in defaults.items():
            kwargs.setdefault(item, value)
    return kwargs, key[0].upper(), gate.gate_id, gate_data.get_gate_name(gate.gate_id)


def _remember_call(key, before, kwargs, gate_data, gate_name_upper, primary_name, gate_id, name) -> None:
    """
    Records in _KNOWN_CALLS what _check_gate made of a call that passed it, `before` being its
    parameters as given and kwargs as _check_gate left them.  Only for a call where _check_gate
    added the gate's defaults and changed nothing else, on a GateData, and not for T, T_INV and
    MUL, whose checks read the dimension, nor with a tag, whose value is checked; for N1 and N2 only with parameter values of the types
    in _KNOWN_VALUE_TYPES (not a prob_dist, whose checks read the dimension), or with a dict given
    as pauli_probs alone (see _known_call).
    """
    if (type(gate_data) is not GateData or primary_name in _MAGIC_GATES or primary_name in _SKIPPED_ANNOTATIONS
            or primary_name in ("MUL", OBSERVABLE_PART, SWEEP)
            or primary_name == "LOGICAL_OBSERVABLE" and ("index" in kwargs or "pauli" in kwargs)
            or "tag" in kwargs):
        return
    gate = gate_data.gateMap.get(primary_name)
    if gate is None or gate.gate_id != gate_id:
        return
    head = (gate_name_upper, primary_name, gate_id, name, gate.arg_count)
    if primary_name in ("N1", "N2") and len(before) == 1 and before[0][0] == "pauli_probs":
        if type(before[0][1]) is dict and len(kwargs) == 1 and "pauli_probs" in kwargs:
            entry = (*head, _PAULI_PROBS)
        else:
            return
    else:
        expected = dict(before)
        if gate.defaults:
            for item, value in gate.defaults.items():
                expected.setdefault(item, value)
        items = tuple(kwargs.items())
        if (len(items) != len(expected)
                or any(a[0] != b[0] or a[1] is not b[1] for a, b in zip(expected.items(), items))):
            return
        if primary_name in _GATE_PARAMS:
            values = (*kwargs.values(),)
            if not all(type(value) in _KNOWN_VALUE_TYPES for value in values):
                return
            entry = _KNOWN_CALLS.get(key)
            if entry is None or entry[:5] != head or type(entry[5]) is not set or len(entry[5]) >= _KNOWN_LIMIT:
                entry = (*head, set())
            entry[5].add(values)
        else:
            entry = (*head, None)
    if len(_KNOWN_CALLS) >= _KNOWN_LIMIT and key not in _KNOWN_CALLS:
        _KNOWN_CALLS.clear()
    _KNOWN_CALLS[key] = entry

@_as_dataclass(init=False, repr=False, eq=False)
class CircuitInstruction:
    """
    Represents a single instruction in a quantum circuit.

    This class encapsulates the details of a quantum gate operation,
    including the gate type, target qudit(s), and associated metadata.

    Attributes:
        gate_data (GateData): Contains information about available gates.
        gate_name (str): The name of the gate.
        qudit_index (int, optional): The index of the primary qudit the gate acts on.
        target_index (int, optional): The index of the target qudit for two-qudit gates.
        gate_id (int): The unique identifier for the gate.
        name (str): The canonical name of the gate.
        params (dict, optional): Additional parameters for specific gates (e.g. noise gates)

    Raises:
        ValueError: If the specified gate is not found in gate_data.
    """
    gate_data: GateData
    gate_name: str
    qudit_index: int = None
    target_index: int = None
    gate_id: int = None
    name: str = None
    params: Optional[dict] = None

    # The methods @dataclass made (see sdim._records).
    def __init__(self, gate_data: GateData, gate_name: str, qudit_index: int = None, target_index: int = None,
                 gate_id: int = None, name: str = None, params: Optional[dict] = None) -> None:
        self.gate_data = gate_data
        self.gate_name = gate_name
        self.qudit_index = qudit_index
        self.target_index = target_index
        self.gate_id = gate_id
        self.name = name
        self.params = params
        self.__post_init__()

    __repr__ = _dataclass_repr("CircuitInstruction", ("gate_data", "gate_name", "qudit_index", "target_index",
                                                      "gate_id", "name", "params"))
    __eq__ = _dataclass_eq("CircuitInstruction", ("gate_data", "gate_name", "qudit_index", "target_index",
                                                  "gate_id", "name", "params"))

    @property
    def tag(self) -> str:
        """The tag of the instruction, as in Stim's `X[tag] 0`, "" without one. It is params["tag"]."""
        tag = (self.params or {}).get("tag", "")
        # With tags off (gatedata._TAGS) some gates store any tag= unread.
        return tag if isinstance(tag, str) else ""

    def __post_init__(self):
        self.gate_id = self.gate_data.get_gate_id(self.gate_name)
        if self.gate_id is None:
            raise ValueError(f"Gate {self.gate_name} not found")
        self.name = self.gate_data.get_gate_name(self.gate_id)

    def __str__(self):
        if self.gate_id is not None and self.gate_id >= 27:
            text = _magic_instruction_text(self.gate_id, self.qudit_index, self.target_index, self.params)
            if text is not None:
                return text
        return f"{self.gate_id} {self.qudit_index} {self.target_index}"



def _own_index(index, num_qudits: int):
    """The index of a gate of a circuit of num_qudits qudits, counted from 0 (None stays None)."""
    if index is None or 0 <= index < num_qudits:
        return index
    if not -num_qudits <= index < 0:
        raise IndexError(f"a gate acts on qudit {index}, but the circuit has {num_qudits} qudits")
    return index + num_qudits


def _later_records(op, records: int):
    """The instruction with every absolute record index moved up by `records`."""
    params = op.params
    if type(params) is not dict:
        return op
    moved = dict(params)
    if type(params.get("rec")) is int and params["rec"] >= 0:
        moved["rec"] = params["rec"] + records
    if type(params.get("expr")) is str:
        moved["expr"] = re.sub(r"rec\s*\[\s*\+?\s*([0-9]+)\s*\]", lambda m: f"rec[{int(m[1]) + records}]", params["expr"])
    if moved == params:
        return op
    return CircuitInstruction(op.gate_data, op.gate_name, op.qudit_index, op.target_index, params=moved)


def _own_operations(circuit) -> list:
    """
    The instructions of the circuit, to put into one with more qudits. A negative index counts back
    from the width of the circuit that holds the gate, so it becomes the index of the qudit it means
    in this circuit.
    """
    n = circuit.num_qudits
    out = []
    for op in circuit.operations:
        if op.name not in ("DETECTOR", "LOGICAL_OBSERVABLE", "TICK", OBSERVABLE_PART):
            q, t = _own_index(op.qudit_index, n), _own_index(op.target_index, n)
            if q != op.qudit_index or t != op.target_index:
                op = CircuitInstruction(op.gate_data, op.gate_name, q, t, params=op.params)
        out.append(op)
    return out


# sdim._backend.make_instructions, once _make_instructions has imported it.
_NATIVE_INSTRUCTIONS = [None]


def _new_instructions(head: tuple, gate_name_upper: str, controls, targets, params) -> list:
    """
    The instructions of one add_gate call, one per qudit or pair of qudits.

    Each instance is made without __init__, and its fields are set in the order of
    CircuitInstruction's __init__, so it equals, pickle for pickle, the one
    CircuitInstruction(gate_data, gate_name_upper, c, t, params=params) makes.  All of them share
    gate_name_upper and params.

    Args:
        head (tuple): (gate_data, gate_id, name) of the gate, name being the gate table's object.
        gate_name_upper (str): The gate name in upper case.
        controls (sequence): The qudit of each instruction (None for a gate without qudits).
        targets (sequence or None): The target of each instruction, as long as controls, or None
            for none.
        params (dict): The parameters.

    Returns:
        list: The new CircuitInstructions.
    """
    if not controls:
        return []
    gate_data, gate_id, name = head
    cls = CircuitInstruction
    # sdim._native makes the same instances, in the same way, without the interpreter loop.  sdim._backend
    # is imported on first use: `import sdim` loads neither it nor the extension.
    native = _NATIVE_INSTRUCTIONS[0]
    if native is None:
        from ._backend import make_instructions as native
        _NATIVE_INSTRUCTIONS[0] = native
    made = native(cls, gate_data, gate_name_upper, controls, targets, gate_id, name, params)
    if made is not None:
        return made
    # The first instance is filled before the others are allocated.  Each instance that is allocated
    # shrinks the room that the class's shared attribute keys have for new names, and when about 24
    # empty instances exist before any attribute is set, the names do not fit: every instance then
    # holds its own dict, two to three times as large, and the class keeps doing so.
    first = cls.__new__(cls)
    first.gate_data = gate_data
    first.gate_name = gate_name_upper
    first.qudit_index = controls[0]
    first.target_index = None if targets is None else targets[0]
    first.gate_id = gate_id
    first.name = name
    first.params = params
    # The others are allocated in C, with no Python call per instance; the loop fills them in (and
    # sets the first one again, to the same values).
    instructions = [first]
    instructions.extend(map(cls.__new__, repeat(cls, len(controls) - 1)))
    if targets is None:
        for instruction, c in zip(instructions, controls):
            instruction.gate_data = gate_data
            instruction.gate_name = gate_name_upper
            instruction.qudit_index = c
            instruction.target_index = None
            instruction.gate_id = gate_id
            instruction.name = name
            instruction.params = params
    else:
        for instruction, c, t in zip(instructions, controls, targets):
            instruction.gate_data = gate_data
            instruction.gate_name = gate_name_upper
            instruction.qudit_index = c
            instruction.target_index = t
            instruction.gate_id = gate_id
            instruction.name = name
            instruction.params = params
    return instructions


# What add_gate and add_gates call to make instructions.  While it is this function, they append
# to the circuit's _OperationStore instead, as long as the circuit has one.
_make_instructions = _new_instructions


_BACKEND = []


def _backend_module():
    """sdim._backend, imported on first use (it imports this module)."""
    if not _BACKEND:
        from . import _backend
        _BACKEND.append(_backend)
    return _BACKEND[0]


# One row of an _OperationStore, the StoreRow of native/src/circuit_store.hpp: gate, head, end, param,
# kind, body.
_ROW = _struct.Struct("=iiqqii")
# The same for NumPy, which `import sdim` does not load.
_ROW_TYPE = [("gate", "i4"), ("head", "i4"), ("end", "i8"), ("param", "i8"), ("kind", "i4"), ("body", "i4")]
_INT64 = _struct.Struct("=q")
_INT32 = _struct.Struct("=i")
_NO_OPERAND = bytes(8)
_ZEROS = [[0] * n for n in range(64)]
_LOOP_GATE, _NO_GATE = -1, -2
_NO_PARAMS = -1
_ODD_ROW = 4
_RECORD_TERMS = 16
# Each operation of the row gets a params dict of its own, with its own copies of the dicts in it, when
# the instructions are made (a row of a reader holds a whole line).
_OWN_VALUES = 32
# With _OWN_VALUES: its own copies of the lists and numpy arrays in it too. The .chp reader gives several gates one list, without this bit.
_OWN_LISTS = 64
# A loop whose rounds share their instruction objects (see _Shared).
_SHARED_ROUNDS = 8
_MAX_ROWS = 2 ** 31 - 1
_ONLY_INT = {int}

# sdim._native once _first_append_known has configured it, for the store's appends and reads: they are
# then single C++ calls, which other threads' native appends cannot come between.
_NATIVE_STORE = [None]
# Held while _OperationStore._params gives a row its dict. A fork releases it in the child.
_PARAMS_LOCK = RLock()


# Held while a _Shared makes its instructions, and how many have made them.
_SHARED_LOCK = RLock()
_SHARED_MADE = [0]


class _Shared:
    """
    Calls whose instructions belong to several circuits: `c * n`, `a + b` and `c.copy()` hold the
    instruction objects of the circuits they are made of.  `store` holds the calls and nothing changes
    it.  `instructions` makes the objects once, for whichever circuit reads its list first, and drops
    the store.  Code can change the objects from then on, so each circuit that holds this object is
    read through its list (see _OperationStore.exposed).

    The C++ circuit_again keeps only the arrays of the calls in `_store`, for most are never read: a
    tuple of those that Python code makes a store of when it asks for it.
    """
    __slots__ = ("_store", "made", "rows")

    def __init__(self, store):
        self._store = store
        self.made = None
        self.rows = store._written_rows()       # with the loops written out

    @property
    def store(self):
        held = self._store
        if type(held) is tuple:
            return _under_lock(_SHARED_LOCK, self._load)
        return held

    def _load(self):
        held = self._store
        if type(held) is tuple:
            made = _store_from(held)
            if self._store is held: self._store = made      # noqa: E701, E702
            held = self._store
        return held

    def instructions(self) -> list:
        if self.made is None:
            return _under_lock(_SHARED_LOCK, self._make)
        return self.made

    def _make(self):
        held = self._store
        if self.made is None and held is not None:
            # From a copy, as making them gives the rows their dicts and writes loops out: another thread, or
            # what a signal handler has interrupted, can still join the calls of `store`.
            if type(held) is tuple: made = _store_from((*held[:6], held[6][:], {**held[7]})).instructions()      # noqa: E701
            else: made = held._clone().instructions()      # noqa: E701
            if self.made is None: _SHARED_MADE[0] += 1; self.made, self._store = made, None      # noqa: E701, E702
        return self.made


def _store_from(arrays):
    """The store of the arrays that the C++ circuit_again keeps for a _Shared, or the store it has."""
    if type(arrays) is not tuple:
        return arrays
    store = _OperationStore()
    rows, qudits, targets, terms, ends, store.heads, store.params, store.odd = arrays
    store.rows, store.qudits, store.targets = bytearray(rows), bytearray(qudits), bytearray(targets)
    if ends:
        store.terms, store.term_ends = bytearray(terms), bytearray(ends)
    return store


def _fill(store, arrays) -> None:
    """Puts the calls of the store `arrays`, which nobody else has, in a new store."""
    for name in ("rows", "qudits", "targets", "terms", "term_ends", "heads", "params", "odd", "folded"):
        setattr(store, name, getattr(arrays, name))


def _head_key(head: tuple) -> tuple:
    """What two of _OperationStore.heads have in common if they hold the same objects."""
    return (id(head[0]), head[1], id(head[2]), head[3], head[4], tuple(map(repr, head[5])) if head[5] else ())


# Loops and not sums over a generator, since CPython 3.13 can crash when there is no memory for a new function.
def _node_rows(nodes) -> int:
    """The number of calls of a list of nodes (see _OperationStore.nodes)."""
    rows = 0
    for node in nodes:
        rows += node.rows if type(node) is _Shared else node[1] * _node_rows(node[0])
    return rows


def _stored_rows(nodes, stores) -> int:
    """At most how many rows _OperationStore._put appends for these nodes."""
    rows = 0
    for node in nodes:
        rows += 1 + (len(stores[id(node)].rows) >> 5 if type(node) is _Shared else _stored_rows(node[0], stores))
    return rows


def _node_leaves(nodes, found: dict) -> dict:
    for node in nodes:
        if type(node) is _Shared:
            found[id(node)] = node
        else:
            _node_leaves(node[0], found)
    return found


def _node_instructions(nodes) -> list:
    """A new list of the instructions of these nodes."""
    if len(nodes) == 1 and type(nodes[0]) is tuple:
        return _node_instructions(nodes[0][0]) * nodes[0][1]
    made = []
    for node in nodes:
        made += node.instructions() if type(node) is _Shared else _node_instructions(node[0]) * node[1]
    return made


def _fresh_instructions(nodes, known) -> list:
    """As _node_instructions, but with objects made for this list alone.  `known` has those of each _Shared once."""
    made = []
    for node in nodes:
        if type(node) is not _Shared:
            made += _fresh_instructions(node[0], known) * node[1]
            continue
        if id(node) not in known:
            held = node.store       # None once another thread has made the instructions
            known[id(node)] = node.instructions() if held is None else held._clone().instructions()
        made += known[id(node)]
    return made


# The params of every call without any, in what the compile passes read (see _OperationStore._pass_params).
_EMPTY = {}

# Without sdim._native, `c * n`, `a + b` and `c.copy()` join circuits of at most this many operations as lists, and
# `a += b` joins lists unless one of the two holds a loop: making so few instructions takes less time than joining
# the arrays in Python does.  A list has no loops, so one that is joined to it later is written out.  The C++ joins
# are as fast as lists, so with it no circuit is too small for them.
_SMALL_CALLS = 64


def _terms_params(head: tuple, pairs) -> dict:
    """
    The params of a call whose parameter is a sum of records, `pairs` listing record, coefficient,
    ...: the head's fixed values, and in the place of None the sum as text for "expr" (as
    sdim.stim_io writes it) or the record's number for any other name.
    """
    made = {}
    for key, value in zip(head[4], head[5]):
        if value is None:
            if key == "expr":
                value = " + ".join([f"rec[{k}]" if c == 1 else f"{c}*rec[{k}]"
                                    for k, c in zip(pairs[::2], pairs[1::2])]) or "0"
            else:
                value = pairs[0]
        made[key] = value
    return made


class _Blocks:
    """
    `_OperationStore.blocks`: one tuple per call, (qudits, targets, gate id, kind, params, gate_data,
    upper-case gate name, gate table's name), as a sequence whose items can be replaced.  A tuple read
    here is kept, and the store reads the call from it from then on, so its lists can be changed.
    """
    __slots__ = ("store",)

    def __init__(self, store):
        self.store = store

    def __len__(self):
        return self.store.count()

    def _index(self, index):
        index, count = operator.index(index), self.store.count()
        if index < 0:
            index += count
        if not 0 <= index < count:
            raise IndexError("block index out of range")
        return index

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self.store._keep(i) for i in range(*index.indices(self.store.count()))]
        return self.store._keep(self._index(index))

    def __setitem__(self, index, block):
        self.store._keep(self._index(index), block)


class _Calls:
    """The calls start to stop of a store, for _block_instructions: iterating gives their tuples."""
    __slots__ = ("store", "start", "stop", "layout")

    def __init__(self, store, start, stop, layout=None):
        self.store, self.start, self.stop, self.layout = store, start, stop, layout

    def __iter__(self):
        return iter(self.store._tuples(self.start, self.stop))


# What the work of a change returns when the store has changed meanwhile (see _OperationStore._change).
_AGAIN = object()


def _reads(method):
    """
    A method(self, layout, ...) of _OperationStore that reads calls one by one: the loops are written out first, and
    it reads again if the rows have moved meanwhile.  It takes the arrays in one line, together with `layout`.  Once
    that is another one it may return anything, but does not raise.
    """
    @wraps(method)
    def read(self, *args, **kwargs):
        while True:
            # Calls that all wait in `pending` are read there: a list made without the extension needs no arrays.
            if self.folded or self.pending and self.rows:
                self._packed()
            layout, folded = self.layout, self.folded
            if folded:
                continue
            made = method(self, layout, *args, **kwargs)
            if self.layout == layout and made is not _AGAIN: return made      # noqa: E701, E702
    return read


class _OperationStore:
    """
    The operations of a circuit that add_gate and add_gates have built, held in a few arrays, with one
    row per call, until code reads `Circuit.operations`, which then makes the CircuitInstructions, once
    (see materialize).  native/circuit-store.md describes the arrays, native/src/circuit_store.hpp
    reads and fills them from C++.

    `rows` (32 bytes per row, _ROW), `qudits` and `targets` (int64 per operation) are bytearrays.
    `heads` lists what calls share, (gate_data, gate id, gate table's name, gate name, parameter names,
    fixed values), and `params` the values of parameters, or the dict of a row once it has been handed out.
    `terms` holds sums of measurement records as numbers, for calls made from a text rather than by
    add_gate: pairs (record, coefficient) of int64, block t ending at pair term_ends[t].
    The row of observable k of a Stim text has k + 1 in its last field, and the instruction made of it has k as
    `_stim_index` (see sdim._observable_sums).
    `odd` holds the tuple of each call that the arrays cannot hold (see _append_block).  Without
    sdim._native, appends go to the list `pending` as tuples, and _pack moves them to the arrays.

    `blocks` gives the calls as the tuples add_gate made of them, (qudits, targets, gate id, kind,
    params, gate_data, upper-case gate name, gate table's name): the call's lists of qudit and target
    indices (qudits is (None,) and targets None where the gate has none), kind telling whether its
    operations have a qudit (1) and a target (2), and the objects they all share.

    The compile passes read the operations as arrays (see block_arrays, made when first asked and
    kept until the next append), and read an instruction only where they need one (__getitem__).

    `nodes` lists what the first `covered` rows are made of when other circuits share their
    instructions: a _Shared, or a pair (nodes, repetitions).  `starts` has the first row of each node,
    counted in the store with its loops.  `short` keeps the arrays with the loops once _unfold has
    written them out (see folded_store).

    The rule for changes.  A signal handler can use the circuit between any two calls that a method makes, and the
    lock does not keep it out, for it runs in the same thread.  So a method that changes a store never leaves it
    half changed.  It looks at the store once, works its result out on objects of its own, and takes it in one line
    that calls nothing, where CPython looks for no signal and for no other thread.  That line first checks that
    `version`, which every change raises, is still what it was.  If not, the work starts again (see _change), so a
    handler that changes the store more often than the work takes can hold it up.  The work makes everything first, so
    that this line needs no memory after its first change, or it takes back what it did.  What the work reads fits
    together whatever a handler does, so an exception is never a sign of a change: it goes out, and the store is as it
    was before or after.  A row that gets its dict from a read is no change.  The C++ append of one row does not
    raise `version`, but while a change runs `readers` sends it through Python.
    Appended rows are worked out behind the old ones (see _tail), as what the arrays hold past the last row counts for
    nothing.  Code that reads several arrays goes by `layout`, which changes when rows that are there already move or
    are replaced, or when the first loop comes, and reads again if it did (see _reads).  What sdim._native does in one call is one step.
    """
    __slots__ = ("version", "layout", "behind", "nodes", "starts", "covered", "leaves", "joined", "short", "_checked", "_exposed",
                 "rows", "qudits", "targets", "heads", "params", "odd", "pending", "terms", "term_ends", "folded", "open_loops", "item_size",
                 "lock", "readers", "closed", "made", "taken", "_cache", "_bare", "_derived", "_known_heads", "_head_table",
                 "indexed", "unread", "kept_core", "shot_forms")

    @classmethod
    def of_text(cls, read, core):
        """
        A store for a circuit that has only been read as an object for the engines, `core` (see _circuit_core.held_core).
        The first use of an array, from Python or C++, calls read(), which reads the text again and gives a store
        that this one takes over.  Until then the slots that are not set here are empty.
        """
        store = cls.__new__(cls)
        store.version = store.layout = store.readers = store.taken = 0
        store.lock, store.closed, store.made, store.kept_core, store.shot_forms = RLock(), False, None, None, None
        store.unread = read, core
        return store

    def __getattr__(self, name):
        # Only for a slot that was empty. Another thread or a signal handler may have filled it since.
        if name in _READ_SLOTS:
            self._read_in()
        return object.__getattribute__(self, name)

    def _read_in(self) -> None:
        """Fills the slots of a store from of_text, all or, after an error, none."""
        _under_lock(self.lock, self._read_locked)

    def _read_locked(self):
        unread = self.unread
        if unread is None:
            return
        made = unread[0]()
        # What only the text gave the object can't be changed. A table can, by whoever reads the gates from now on.
        core = None if unread[1][1] else (self.version, len(made.rows), unread[1])
        # A signal handler may have come first. This line calls nothing (see the rule above).
        if self.unread is unread: self.behind, self.indexed, self.nodes, self.starts, self.covered, self.leaves, self.joined, self.short, self._checked, self._exposed, self.qudits, self.targets, self.heads, self.params, self.odd, self.pending, self.terms, self.term_ends, self.folded, self.open_loops, self.item_size, self._cache, self._bare, self._derived, self._known_heads, self._head_table, self.kept_core, self.rows, self.unread = None, made.indexed, made.nodes, made.starts, made.covered, made.leaves, made.joined, made.short, made._checked, made._exposed, made.qudits, made.targets, made.heads, made.params, made.odd, made.pending, made.terms, made.term_ends, made.folded, made.open_loops, made.item_size, made._cache, made._bare, made._derived, made._known_heads, made._head_table, core, made.rows, None      # noqa: E701, E702

    def _with_table(self, old, table) -> "_OperationStore":
        """This store, that nobody else has yet, with the gate table `table` for its calls in the place of `old`."""
        self._pack()
        self.heads = [(table, *head[1:]) if head[0] is old else head for head in self.heads]
        self.odd = {row: (*block[:5], table, *block[6:]) if block[5] is old else block for row, block in self.odd.items()}
        self._known_heads, self._head_table, self._cache, self._bare, self._derived = {}, None, None, None, {}
        return self

    def __init__(self, blocks=()):
        self.unread = self.kept_core = None
        self.version = self.layout = 0
        self.behind = None          # for _tail
        self.rows = bytearray()
        self.qudits = bytearray()
        self.targets = bytearray()
        self.heads = []
        self.params = []
        self.odd = {}
        self.pending = []
        self.terms = bytearray()
        self.term_ends = bytearray()
        # Whether a row is a loop (see _unfold), and the rows of the loops that are not closed yet.
        self.folded = False
        self.open_loops = []
        self.item_size = 8
        # Held while the list is made (see materialize): an append that sees `closed` set waits
        # for it, then adds itself to the list if the list was made without it (see late).
        self.lock = RLock()
        self.readers = 0
        self.closed = False
        self.made = None
        self.taken = 0
        self._cache = None
        # The same without the params of the sums held as numbers (see block_arrays).
        self._bare = None
        # What instructions_at and subset made from the arrays in _cache, kept as long as they are.
        self._derived = {}
        self._known_heads = {}      # the index of heads of _head and _head_at
        self._head_table = None     # and the one that the C++ store_put_calls keeps
        self.indexed = None         # what sdim._observable_sums.repeat has found in the rows
        self.nodes, self.starts, self.covered = [], [], 0
        self.leaves = {}            # the _Shared in nodes, by id
        self.joined = {}            # id of a _Shared: where its heads, params and terms are here
        self.short = None
        self._checked, self._exposed = -1, False
        self.shot_forms = None      # what sdim._symbol_run.one_shot keeps for later calls
        for block in blocks:
            self._append_block(block)

    blocks = property(_Blocks)

    def count(self) -> int:
        """The number of calls: the rows, with the loops written out."""
        while True:
            if self.folded:
                self._unfold()
            layout, count = self.layout, (len(self.rows) >> 5) + len(self.pending)
            if self.layout == layout and not self.folded:
                return count

    def _packed(self) -> int:
        """count(), once every call is in the arrays."""
        while True:
            if self.pending:
                self._pack()
            if self.folded:
                self._unfold()
            count = len(self.rows) >> 5
            if not self.folded and not self.pending:
                return count

    def _change(self, work, *args):
        """
        What work(version, *args) returns, a method that follows the rule above: it takes its result only if `version`
        has not changed, and returns _AGAIN if it has.  An exception goes out as it is.
        """
        # `held` written out around the loop, since each step of a short call on a circuit comes here.
        lock, readers = self.lock, None
        outer = lock._is_owned()
        if _FORKING and not outer:
            _let_fork()
        try:
            if not outer:
                lock.acquire()
            readers = self.readers
            self.readers = readers + 1
            while True:
                seen = self.version
                made = work(seen, *args)
                if made is _AGAIN:
                    continue
                break
            result = made       # so that no jump of the loop leaves the `try` on Python 3.13
        finally:
            if readers is not None:
                self.readers = readers
            if not outer:
                try:
                    lock.release()
                except RuntimeError:
                    pass
        return result

    def _tail(self) -> "_OperationStore":
        """
        A store with the last row of this one, to append rows to that go behind it, which _take_behind then takes.  The
        two share the arrays of operands, params and sums, where only the rows say what counts, and the heads.
        """
        tail = _OperationStore()
        tail.behind = (self, self.version)
        rows, tail.qudits, tail.targets, tail.heads, tail.params, tail.terms, tail.term_ends, tail._known_heads, tail._head_table = self.rows, self.qudits, self.targets, self.heads, self.params, self.terms, self.term_ends, self._known_heads, self._head_table
        tail.rows = rows[-32:]
        return tail

    def _take_behind(self, tail, nodes=None, starts=(), leaves=None, made=None, packed=0, open_loops=None, fields=None, wide=0) -> bool:
        """
        Takes the rows that `tail` has after its first, and with `nodes` what they are made of, with the rows of
        `tail` where each starts.  False, with no change, if this store has changed since _tail.
        """
        _, seen = tail.behind
        rows, held, after = self.rows, len(self.nodes), seen + 1
        count = len(rows) >> 5
        shift = count - 1 if count else 0
        more, odd = tail.rows[32:] if count else tail.rows, {row + shift: tail.odd[row] for row in tail.odd}
        starts, folded, pending = [start + shift for start in starts], self.folded or tail.folded, self.pending[packed:]
        if pending:
            return False                        # calls that came before those of `tail`
        # The code that reads calls one by one has to write a new loop out first.
        layout = self.layout + (folded and not self.folded)
        cache, bare, derived, checked, loops = self._cache, self._bare, self._derived, self._checked, self.open_loops
        if open_loops is not None:
            loops = open_loops
        if nodes is not None:
            cache, bare, derived, checked, covered = None, None, {}, made, count + (len(more) >> 5)
        else:
            nodes, leaves, covered = (), {}, self.covered
        if fields is None:
            fields = {"num_qudits": 0}
        cut, past, rows_past = self._cutter(), slice(held, None), slice(32 * count, None)
        # What an error takes back.  That must need no memory, not even for an iterator.
        joined = tail.joined
        # `joined` before `leaves`, which keeps the node so long: another one could get its id.
        new = iter([(self.joined, key) for key in joined if key not in self.joined]
                   + [(self.leaves, key) for key in leaves if key not in self.leaves] + [(self.odd, key) for key in odd])
        old = iter([(key, self.joined[key]) for key in joined if key in self.joined])
        qudits, targets, terms, term_ends, head_table = tail.qudits, tail.targets, tail.terms, tail.term_ends, tail._head_table
        try:
            # The rows first: when something views them, nothing has changed yet.  The terms before `joined`, whose
            # entries say where in them a node has its own: terms that no row needs do no harm.  From self.qudits on
            # nothing needs memory, which a tuple of more than three values would.
            if self.version == seen: self.rows += more; self.nodes += nodes; self.starts += starts; self.leaves |= leaves; self.terms = terms; self.term_ends = term_ends; self.joined |= joined; self.odd |= odd; self.qudits = qudits; self.targets = targets; self._head_table = head_table; self.folded = folded; self.covered = covered; self.pending = pending; self.open_loops = loops; self._cache = cache; self._bare = bare; self._derived = derived; self._checked = checked; self.layout = layout; self.version = after; fields["num_qudits"] = wide; return True      # noqa: E701, E702
        except BufferError:
            if self.version == seen: self.rows = self.rows[:]; self.layout = layout + 1      # noqa: E701, E702
        except BaseException:
            if self.version == seen:
                if cut is not None: cut(self, held, count)      # noqa: E701
                else: del self.nodes[past]; del self.starts[past]; del self.rows[rows_past]      # noqa: E701, E702
            # An entry that is left when a signal handler has changed the store meanwhile does no harm, as its node
            # is in `leaves` and its terms are in `terms`.
            for table, key in new:
                if self.version == seen and key in table: del table[key]      # noqa: E701
            for key, value in old:
                if self.version == seen: self.joined[key] = value      # noqa: E701
            raise
        return False

    def append(self, block) -> None:
        # A Program holds the same lock from its first read through cache publication.
        _under_lock(self.lock, self._append, block)

    def _append(self, block):
        self._append_block(block)
        if self.closed:
            self.late()

    def _append_block(self, block) -> None:
        """
        Appends the tuple of a call (see `blocks`): as a plain row if its tuple can be made again from
        one, else as an odd row that keeps it (indices outside int64 or not exact ints, ...).  The C++
        store_append does the same.
        """
        native = _native_store()
        if native is None:
            if (len(self.rows) >> 5) + len(self.pending) >= _MAX_ROWS:
                raise OverflowError("a circuit holds at most 2**31 - 1 add_gate calls and loops")
            self.version += 1; self.pending += [block]      # noqa: E701, E702
            return
        if self.pending:
            self._pack()        # appended before the extension was loaded
        # No signal handler or thread runs between the two: the next change sees the new row or neither.
        self.version += 1; native.store_append(self, block)      # noqa: E701, E702

    def _pack(self) -> None:
        """Moves the calls in `pending` to the arrays, with the params dicts they have."""
        self._change(self._pack_now)

    def _pack_now(self, seen):
        count = len(self.pending)
        if not count:
            return None
        tail, blocks = self._tail(), self.pending[:count]
        first = len(tail.rows) >> 5
        end = _ROW.unpack_from(tail.rows, 0)[2] if first else 0
        slot = len(tail.params)
        columns = tail._pack_plain(blocks, end)
        if columns is None:
            columns = tail._pack_each(blocks, first, end)
        rows, qudits, targets, params = columns
        tail._extend("qudits", 8 * end, qudits)
        tail._extend("targets", 8 * end, targets)
        # The slots in the rows count from the length that params had.
        if tail.params[slot:]: return _AGAIN      # noqa: E701, E702
        else: tail.params += params      # noqa: E701, E702
        tail.rows += rows
        # A fork copies all of it or nothing, as no other thread runs while it is taken.
        return None if self._take_behind(tail, packed=count) else _AGAIN

    def _head(self, block) -> int:
        """The index in `heads` of the head of a plain call, whose params are a dict of the call's own."""
        _, _, gate_id, _, _, gate_data, gate_name, name = block
        key = (id(gate_data), gate_id, id(name), gate_name)
        known, heads, new = self._known_heads, self.heads, [(gate_data, gate_id, name, gate_name, (), ())]
        while True:
            head, at = known.get(key), len(heads)
            if head is not None:
                return head
            if not heads[at:]: heads += new; known[key] = at; return at      # noqa: E701, E702

    def _head_at(self, head) -> int:
        """
        The index in `heads` of one with the same objects as `head`, which is added if there is none.
        _known_heads has the index of the first len heads, len being its entry None.  The C++ HeadIndex
        does the same with a table of its own.
        """
        known, heads, key, new = self._known_heads, self.heads, _head_key(head), [head]
        while True:
            count = len(heads)
            for at in range(known.get(None, 0), count):
                known.setdefault(_head_key(heads[at]), at)
            after = count + 1
            at = known.get(key)
            if at is not None:
                known[None] = count
                return at
            if not heads[count:]: heads += new; known[key], known[None] = count, after; return count      # noqa: E701, E702

    def _pack_plain(self, blocks, end):
        """(rows, qudits, targets, params) of calls that are all plain (see _plain_columns), else None."""
        qudits, targets, params, rows = [], [], [], []
        known, slot = {}, len(self.params)
        for block in blocks:
            if type(block) is not tuple or len(block) != 8:
                return None
            controls, block_targets, gate_id, kind, values, gate_data, gate_name, name = block
            # A call like one of this kind before needs only the checks of its qudits and params.
            key = (gate_id, kind, gate_name, id(gate_data), id(name), type(gate_id), type(kind), type(gate_name))
            head = known.get(key)
            if head is None:
                if self._plain_columns(block) is None:
                    return None
                head = known[key] = self._head(block)
            if type(values) is not dict:
                return None
            if kind:
                n = len(controls)
                if type(controls) is not list or not n:
                    return None
                qudits += controls
                if kind == 3:
                    if type(block_targets) is not list or len(block_targets) != n:
                        return None
                    targets += block_targets
                elif block_targets is not None:
                    return None
                else:
                    targets += _ZEROS[n] if n < 64 else [0] * n
                end += n
            else:
                if controls != (None,) or type(controls) is not tuple or block_targets is not None:
                    return None
                qudits.append(0)
                targets.append(0)
                end += 1
            params.append(values)
            rows.append(_ROW.pack(gate_id, head, end, slot, kind, 0))
            slot += 1
        if not _ONLY_INT.issuperset(map(type, qudits)) or not _ONLY_INT.issuperset(map(type, targets)):
            return None
        try:
            return b"".join(rows), array("q", qudits), array("q", targets), params
        except OverflowError:
            return None

    def _pack_each(self, blocks, row, end):
        """The same for any calls, one by one; the tuples of those the arrays cannot hold go to `odd`."""
        rows, qudits, targets, params = [], bytearray(), bytearray(), []
        for row, block in enumerate(blocks, row):
            plain = self._plain_columns(block)
            if plain is None:
                self.odd[row] = block
                rows.append(_ROW.pack(_NO_GATE, 0, end, _NO_PARAMS, _ODD_ROW, 0))
                continue
            qudits += plain[0]
            targets += plain[1]
            end += len(plain[0]) if block[3] else 1
            rows.append(_ROW.pack(block[2], self._head(block), end, len(self.params) + len(params), block[3], 0))
            params.append(block[4])
        return b"".join(rows), qudits, targets, params

    @staticmethod
    def _plain_columns(block):
        """The int64 arrays of the qudits and targets of a plain row (see _append_block), else None."""
        if type(block) is not tuple or len(block) != 8:
            return None
        controls, targets, gate_id, kind, params, _, gate_name, name = block
        if (type(gate_id) is not int or not 0 <= gate_id < 2 ** 31 or type(kind) is not int or type(params) is not dict
                or type(name) is not str or type(gate_name) is not str or gate_name.upper() != gate_name):
            return None
        if kind == 0:
            if targets is None and type(controls) is tuple and controls == (None,):
                return _NO_OPERAND, _NO_OPERAND
            return None
        if kind not in (1, 3) or type(controls) is not list or not _ONLY_INT.issuperset(map(type, controls)) or not controls:
            return None
        if kind == 1:
            if targets is not None:
                return None
        elif (type(targets) is not list or len(targets) != len(controls)
                or not _ONLY_INT.issuperset(map(type, targets))):
            return None
        try:
            return array("q", controls), bytes(8 * len(controls)) if kind == 1 else array("q", targets)
        except OverflowError:
            return None

    def _open_loop(self, repetitions: int) -> None:
        """Starts a loop around the rows appended until _close_loop. Loops nest."""
        if not 0 <= repetitions < 2 ** 63:
            raise ValueError("a loop repeats at least 0 and less than 2**63 times")
        self._change(self._open_loop_now, repetitions)

    def _open_loop_now(self, seen, repetitions):
        if self.pending:
            self._pack()
        tail, count = self._tail(), len(self.rows) >> 5
        if count >= _MAX_ROWS:
            raise OverflowError("a circuit holds at most 2**31 - 1 add_gate calls and loops")
        end = _ROW.unpack_from(tail.rows, 0)[2] if tail.rows else 0
        tail.rows += _ROW.pack(_LOOP_GATE, 0, end, repetitions, 0, 0)
        tail.folded = True
        return None if self._take_behind(tail, open_loops=self.open_loops + [count]) else _AGAIN

    def _extend(self, name: str, size: int, more) -> None:
        """
        Adds `more` to the first `size` bytes of a buffer.  Bytes past them are what an append that failed
        has left.  A buffer that something views cannot change its size: a copy takes its place.
        """
        buffer = getattr(self, name)
        if len(buffer) != size:
            buffer = buffer[:size]
        try:
            buffer += more
        except BufferError:
            buffer = buffer + more
        setattr(self, name, buffer)

    def _append_terms(self, head: tuple, qudits, records, coefs, q: int, before: int) -> None:
        """
        StoreWriter::terms_row (qudits None) and record_row of native/src/circuit_store.hpp: appends a
        call whose parameter is the sum of coefs[i] * rec[records[i]] mod q, or one record.  The records
        are lookbacks, and `before` is the number of records before the call, not read inside a loop, where
        every lookback is taken.
        """
        self._change(self._append_terms_now, head, qudits, records, coefs, q, before)

    def _append_terms_now(self, seen, head, qudits, records, coefs, q, before):
        if self.pending:
            self._pack()
        tail, inside = self._tail(), bool(self.open_loops)
        sums = {}
        for record, coef in zip(records, coefs):
            if record >= 0 or not inside and before + record < 0:
                raise ValueError(f"rec[{record}] is not one of the {before} records before it")
            sums[record] = (sums.get(record, 0) + coef) % q
        pairs = [x for record in sorted(sums) if sums[record] for x in (record, sums[record])]
        if len(self.rows) >> 5 >= _MAX_ROWS:
            raise OverflowError("a circuit holds at most 2**31 - 1 add_gate calls and loops")
        end = _ROW.unpack_from(tail.rows, 0)[2] if tail.rows else 0
        ends = len(tail.term_ends) >> 3
        last = _INT64.unpack_from(tail.term_ends, 8 * ends - 8)[0] if ends else 0
        values = array("q", [0] if qudits is None else qudits)
        tail._extend("terms", 16 * last, array("q", pairs))
        tail._extend("term_ends", 8 * ends, _INT64.pack(last + len(pairs) // 2))
        tail._extend("qudits", 8 * end, values)
        tail._extend("targets", 8 * end, bytes(8 * len(values)))
        tail.rows += _ROW.pack(head[1], self._head_at(head), end + len(values), -2 - ends,
                               _RECORD_TERMS | (qudits is not None), 0)
        return None if self._take_behind(tail) else _AGAIN

    def _append_sums(self, head: tuple, records, ends, coefs, q: int, before: int = 0) -> None:
        """
        One _append_terms (with qudits None) per entry of `ends`, in one call: call i sums
        coefs[j] * rec[records[j]] mod q for j from ends[i - 1] to ends[i] - 1.  records, ends and coefs
        are arrays of integers.  Every record is a lookback from the row, so negative, and `before` is
        the number of records before these rows, which is not read inside a loop.  A record that does
        not exist raises a ValueError and appends nothing.
        """
        from ._tls import np
        records, ends, coefs = (np.ascontiguousarray(x, dtype=np.int64) for x in (records, ends, coefs))
        if records.ndim != 1 or ends.ndim != 1 or coefs.shape != records.shape:
            raise ValueError("the ends and coefficients do not fit the records")
        _under_lock(self.lock, self._append_sums_locked, head, records, ends, coefs, q, before)

    def _append_sums_locked(self, head, records, ends, coefs, q, before):
        from ._tls import np
        if self.pending:
            self._pack()
        native = _native_store()
        self.version += 1
        if native is not None and native.store_terms_rows(self, head, records, ends, coefs, q, before):
            return
        if q < 2:
            raise ValueError("the dimension of a sum of records is at least 2")
        if np.any(np.diff(ends, prepend=0) < 0):
            raise ValueError("the ends of the sums are not in order")
        if (int(ends[-1]) if len(ends) else 0) != len(records):
            raise ValueError("the ends and coefficients do not fit the records")
        for record in records.tolist():
            if record < 0 and (self.open_loops or before + record >= 0):
                continue
            raise ValueError(f"rec[{record}] is not one of the {before} records before it")
        records, coefs, start = records.tolist(), coefs.tolist(), 0
        for end in ends.tolist():
            self._append_terms(head, None, records[start:end], coefs[start:end], q, before)
            start = end

    def _close_loop(self) -> None:
        self._change(self._close_loop_now)

    def _close_loop_now(self, seen):
        if self.pending:
            self._pack()
        seen, loops, rows = self.version, self.open_loops, self.rows
        if not loops:
            raise ValueError("no loop is open")
        at, after, layout = loops[-1], seen + 1, self.layout + 1
        # A bytearray put at a slice that is there takes no memory, nor do single assignments.  Those of several names do.
        body, place, outer = bytearray(_INT32.pack((len(rows) >> 5) - at - 1)), slice(32 * at + 28, 32 * at + 32), loops[:-1]
        if self.version == seen: rows[place] = body; self.open_loops = outer; self.layout = layout; self.version = after; return None      # noqa: E701, E702
        return _AGAIN

    def exposed(self) -> bool:
        """
        Whether code has been given instructions that this store's circuit shares.  It may have changed
        them, so the circuit is then read through `Circuit.operations`, which holds the same objects.
        """
        if not self.nodes or self._exposed:
            return self._exposed
        made = _SHARED_MADE[0]
        if made != self._checked:
            leaves = {**self.leaves}
            self._exposed, self._checked = any([leaves[key].made is not None for key in leaves]), made
        return self._exposed

    def runs_gate(self, gate_ids) -> bool:
        """Whether a call that runs has one of these gate ids, without writing the loops out."""
        return self.held(self._runs_gate, gate_ids)

    def _runs_gate(self, gate_ids):
        if self.pending:
            self._pack()
        skip, rows, odd = 0, self.rows[:], self.odd
        for row, (gate_id, _, _, times, _, body) in enumerate(_ROW.iter_unpack(rows)):
            if row < skip:
                continue
            if gate_id == _LOOP_GATE:
                if not times:
                    skip = row + 1 + body
                continue
            if (odd[row][2] if gate_id == _NO_GATE else gate_id) not in gate_ids:
                continue
            return True
        return False

    def _written_rows(self) -> int:
        """The number of rows with the loops written out, which this does not do."""
        if not self.folded:
            return len(self.rows) >> 5
        total, open_loops, times = 0, [], 1
        for row, (gate_id, _, _, repetitions, _, body) in enumerate(_ROW.iter_unpack(bytes(self.rows))):
            while open_loops and row > open_loops[-1][0]:
                times = open_loops.pop()[1]
            if gate_id == _LOOP_GATE:
                open_loops.append((row + body, times))
                times *= repetitions
            else:
                total += times
        return total

    def _short_arrays(self):
        """
        (rows, qudits, targets, odd, covered) with the loops, after _unfold: those of `short` and the
        rows that were appended since.  None if the loops are back in the arrays.
        """
        short, now, now_qudits, now_targets, now_odd, now_covered = self.short, self.rows, self.qudits, self.targets, {**self.odd}, self.covered
        if short is None:
            return None
        rows, qudits, targets, odd, covered, written = short
        count = len(now) >> 5
        shift = (len(rows) >> 5) - written
        if now_covered >= written:
            covered = now_covered + shift
        if count > written:
            from ._tls import np
            more = np.frombuffer(bytes(now[32 * written:]), dtype=_ROW_TYPE).copy()
            start = _ROW.unpack_from(now, 32 * written - 32)[2] if written else 0
            # The last row says where the operands end: an append that an exception has stopped can leave more.
            size = _ROW.unpack_from(rows, len(rows) - 32)[2] if rows else 0
            end = int(more["end"][-1])
            more["end"] += size - start
            rows = rows + more.tobytes()
            qudits, targets = qudits[:8 * size] + now_qudits[8 * start:8 * end], targets[:8 * size] + now_targets[8 * start:8 * end]
            odd = {**odd, **{row + shift: now_odd[row] for row in now_odd if row >= written}}
        return rows, qudits, targets, odd, covered

    def _refold(self) -> None:
        """Puts the loops back in the arrays that _unfold has written out."""
        if self.short is not None:
            self._change(self._refold_now)

    def _refold_now(self, seen):
        if self.short is None:
            return None
        arrays = self._short_arrays()
        if arrays is None:
            return _AGAIN
        rows, qudits, targets, odd, covered = arrays
        rows, qudits, targets, odd, derived = bytearray(rows), bytearray(qudits), bytearray(targets), {**odd}, {}
        after, layout = seen + 1, self.layout + 1
        if self.version == seen: self.short, self.rows, self.qudits, self.targets, self.odd, self.covered, self.folded, self._cache, self._bare, self._derived, self.layout, self.version = None, rows, qudits, targets, odd, covered, True, None, None, derived, layout, after; return None      # noqa: E701, E702
        return _AGAIN

    def folded_store(self) -> "_OperationStore":
        """
        The calls as they are now with their loops, for code that reads them: a store of its own, to read only, that
        no later change of this one reaches.  It has the rows to itself.  The operands, terms, heads and params it
        shares, whose parts that its rows name stay as they are.  This store still is in that state while its
        `version` and the length of its `rows` are those that the returned one had.
        """
        return self._change(self._snapshot_now, True)

    def written_store(self) -> "_OperationStore":
        """folded_store(), with the loops written out, here too."""
        return self._change(self._snapshot_now, False)

    def _snapshot_now(self, seen, loops):
        # Read before `view`, which may be another store with the calls of that version.
        seen = self.version
        if loops:
            view = self._folded()
        else:
            self._packed()
            view = self
        store = _OperationStore()
        store.rows, store.qudits, store.targets, store.heads, store.params, store.terms, store.term_ends, store.odd, store.nodes, store.starts, store.leaves, store.covered, store.folded, store.open_loops, store.layout, store.version = view.rows[:], view.qudits, view.targets, view.heads, view.params, view.terms, view.term_ends, {**view.odd}, view.nodes[:], view.starts[:], {**view.leaves}, view.covered, view.folded, view.open_loops, self.layout, self.version      # noqa: E701, E702
        return store if store.version == seen else _AGAIN

    def held(self, work, *args):
        """
        work(*args) while the lock is held. A racing append in C++ then goes through Python, which waits for it (see `readers`).
        """
        # `under_lock` written out, since many short calls come here.
        lock, readers = self.lock, None
        outer = lock._is_owned()
        if _FORKING and not outer:
            _let_fork()
        try:
            if not outer:
                lock.acquire()
            readers = self.readers
            self.readers = readers + 1
            result = work(*args)
        finally:
            if readers is not None:
                self.readers = readers
            if not outer:
                try:
                    lock.release()
                except RuntimeError:
                    pass
        return result

    def _folded(self) -> "_OperationStore":
        """This store, or when its loops have been written out another one that has them.  Not after the next change."""
        return self._change(self._folded_now)

    def _folded_now(self, seen):
        if self.pending:
            self._pack()
        seen = self.version
        if self.folded or self.short is None:
            return self
        store, arrays = _OperationStore(), self._short_arrays()
        if arrays is None:
            return _AGAIN
        store.rows, store.qudits, store.targets, store.odd, store.covered = arrays
        store.heads, store.params, store.terms, store.term_ends, store.nodes, store.starts, store.leaves = self.heads, self.params, self.terms, self.term_ends, self.nodes, self.starts, self.leaves
        store.folded = True
        return store if self.version == seen else _AGAIN

    def _slice(self, start: int, stop: int) -> "_OperationStore":
        """A new store of the rows start to stop, whole loops, with the params and terms they use."""
        store = _OperationStore()
        native = _native_store()
        if native is not None:
            native.store_slice(self, store, start, stop)
            return store
        from ._tls import np
        rows = np.frombuffer(bytes(self.rows[32 * start:32 * stop]), dtype=_ROW_TYPE).copy()
        first = _ROW.unpack_from(self.rows, 32 * start - 32)[2] if start else 0
        last = int(rows["end"][-1]) if len(rows) else first
        rows["end"] -= first
        store.qudits, store.targets = bytearray(self.qudits[8 * first:8 * last]), bytearray(self.targets[8 * first:8 * last])
        loops = rows["gate"] == _LOOP_GATE
        store.folded = bool(loops.any())
        odd = {**self.odd}
        store.odd = {row - start: odd[row] for row in odd if start <= row < stop}
        if start == 0 and stop == len(self.rows) >> 5:
            store.params, store.terms, store.term_ends = self.params[:], self.terms[:], self.term_ends[:]
            store.heads = self.heads[:]
        else:
            plain = ~loops & (rows["kind"] & _ODD_ROW == 0)
            used, at = np.unique(rows["head"][plain], return_inverse=True)
            rows["head"][plain] = at.reshape(-1)
            rows["head"][~loops & ~plain] = 0
            store.heads = [self.heads[head] for head in used.tolist()]
            param = rows["param"]
            slots, at = np.unique(param[~loops & (param >= 0)], return_inverse=True)
            param[~loops & (param >= 0)] = at.reshape(-1)
            store.params = [self.params[slot] for slot in slots.tolist()]
            blocks, at = np.unique(-2 - param[~loops & (param <= -2)], return_inverse=True)
            param[~loops & (param <= -2)] = -2 - at.reshape(-1)
            ends = []
            for block in blocks.tolist():
                begin = _INT64.unpack_from(self.term_ends, 8 * block - 8)[0] if block else 0
                end, = _INT64.unpack_from(self.term_ends, 8 * block)
                store.terms += self.terms[16 * begin:16 * end]
                ends.append(len(store.terms) >> 4)
            store.term_ends = bytearray(array("q", ends))
        store.rows = bytearray(rows.tobytes())
        return store

    def share(self):
        """
        The nodes of this store (a tuple), all its calls being in them from then on, for a circuit that
        is to share its instructions.  None if the list has been made or a loop is still open.
        """
        return self._change(self._share_now)

    def _share_now(self, seen):
        if not self._cover():
            return None
        seen, covered, count = self.version, self.covered, len(self.rows) >> 5
        if covered == count and self.version == seen and not self.pending: return (*self.nodes,)      # noqa: E701, E702
        return _AGAIN

    def _clone(self) -> "_OperationStore":
        """A store of the same calls, which no other code has and which gives the rows without a dict one of its own."""
        store = _OperationStore()
        store.rows, store.qudits, store.targets, store.heads, store.params, store.terms, store.term_ends, store.odd, store.folded = self.rows[:], self.qudits[:], self.targets[:], self.heads[:], self.params[:], self.terms[:], self.term_ends[:], {**self.odd}, self.folded
        return store

    def _cover(self) -> bool:
        """Puts the calls that no node holds in a new one.  False where share gives None."""
        if self.closed or self.open_loops or self.exposed():
            return False
        if not self.pending and self.covered == len(self.rows) >> 5:
            return True
        return self._change(self._cover_now)

    def _cover_now(self, seen):
        if self.closed or self.open_loops or self.exposed():
            return False
        if self.pending:
            self._pack()
        seen, covered, held = self.version, len(self.rows) >> 5, len(self.nodes)
        if self.covered < covered:
            view = self._folded()
            count, start, after = len(view.rows) >> 5, view.covered, seen + 1
            nodes, starts, leaves = [], [], {}
            if start < count:
                if self.version != seen:
                    return _AGAIN
                leaf = _Shared(view._slice(start, count))
                nodes, starts, leaves = [leaf], [start], {id(leaf): leaf}
            cut, past, new = self._cutter(), slice(held, None), iter([key for key in leaves if key not in self.leaves])
            try:
                if self.version == seen: self.nodes += nodes; self.starts += starts; self.leaves |= leaves; self.covered, self.version = covered, after; return True      # noqa: E701, E702
            except BaseException:
                if self.version == seen:
                    if cut is not None: cut(self, held, covered)      # noqa: E701
                    else: del self.nodes[past]; del self.starts[past]      # noqa: E701, E702
                for key in new:
                    if self.version == seen and key in self.leaves: del self.leaves[key]      # noqa: E701
                raise
        return True if self.version == seen else _AGAIN

    def _cutter(self):
        """
        The C++ function that takes the nodes and rows from two places on out, after a join that failed, or None.
        Out of memory a list may not even get shorter, which it does without the allocator.  The caller gets it
        before the join and calls it itself, as a signal handler could run at the start of a Python function.
        """
        native = _native_store()
        return None if native is None else native.store_cut

    def join(self, nodes, fields=None, width=0) -> bool:
        """
        Appends the calls of `nodes` (see share).  Nodes that this store ends with become a loop, or one
        more round of it.  False, with no change, if the instructions of one have been made.  fields["num_qudits"], of
        the __dict__ of a circuit, grows to `width` in the same step.
        """
        return self._change(self._join_now, nodes, {"num_qudits": 0} if fields is None else fields, width)

    def _join_now(self, seen, nodes, fields, width):
        made, derived = _SHARED_MADE[0], {}
        if not self.rows and not self.pending and not self.closed and len(nodes) == 1:
            started = self._start(seen, nodes[0], made, fields, max(fields["num_qudits"], width))
            if started:
                return started
        leaves = _node_leaves(nodes, {})
        # Over the keys: CPython 3.13 can crash when there is no memory for the iterator of items().
        stores = {key: leaves[key].store for key in leaves}
        if self.closed or None in stores.values() or not self._cover():
            return False
        self._refold()
        seen, rows, held, begins, covered, wide = self.version, self.rows, self.nodes, self.starts, self.covered, fields["num_qudits"]
        if width > wide:
            wide = width
        if not nodes:
            if self.version == seen: fields["num_qudits"] = wide; return True      # noqa: E701, E702
            return _AGAIN
        total, count, size, after, layout = len(rows) >> 5, len(held), len(nodes), seen + 1, self.layout + 1
        if self.closed or self.pending or self.short is not None or covered != total:
            return _AGAIN
        if total + _stored_rows(nodes, stores) > _MAX_ROWS:
            return False
        # An error (out of memory) leaves the calls as they were.
        ends_with = held[-1] if count else None
        if type(ends_with) is tuple and ends_with[0] == nodes and ends_with[1] < 2 ** 62:
            # No memory is needed in the last line, as in _close_loop_now.
            at, loop = begins[-1], (nodes, ends_with[1] + 1)
            times, place = bytearray(_INT64.pack(_ROW.unpack_from(rows, 32 * at)[3] + 1)), slice(32 * at + 16, 32 * at + 24)
            if self.version == seen: held[-1] = loop; rows[place] = times; fields["num_qudits"] = wide; self._cache = self._bare = None; self._derived = derived; self._checked = made; self.layout = layout; self.version = after; return True      # noqa: E701, E702
        elif size <= count and tuple(held[count - size:]) == nodes and total < _MAX_ROWS:
            at = begins[count - size]
            end = _ROW.unpack_from(rows, 32 * at - 32)[2] if at else 0
            loop = _ROW.pack(_LOOP_GATE, 0, end, 2, _SHARED_ROUNDS, total - at)
            loops = rows[:32 * at] + loop + rows[32 * at:32 * total]
            old = {**self.odd}
            odd = {row + (row >= at): old[row] for row in old}
            kept, starts, covered = held[:count - size] + [(nodes, 2)], begins[:count - size + 1], total + 1
            if self.version == seen: self.rows, self.odd, self.nodes, self.starts, self.covered, self.folded, self._cache, self._bare, self._derived, self._checked, self.layout, self.version = loops, odd, kept, starts, covered, True, None, None, derived, made, layout, after; fields["num_qudits"] = wide; return True      # noqa: E701, E702
        else:
            tail, starts = self._tail(), []
            for node in nodes:
                starts.append(len(tail.rows) >> 5)
                if not tail._put(node, stores, 0):
                    return _AGAIN
            if tail.behind[1] == seen and self._take_behind(tail, nodes, starts, leaves, made=made, fields=fields, wide=wide):
                return True
        return _AGAIN

    def start_with(self, other, fields=None):
        """
        `join` of all nodes of `other` to a store without calls: a copy of the arrays, however many nodes
        they are of.  Returns a copy of `fields`, the __dict__ of the circuit of `other`, as it is with these calls.
        None, with no change, where other.share() gives None.
        """
        return other._change(other._give_to, self, {} if fields is None else fields)

    def _give_to(self, seen, store, fields):
        if not self._cover():
            return None
        seen = self.version
        view = self._folded()
        # All in one line, so that the copies are of one state of the two stores.
        store.rows, store.qudits, store.targets, store.heads, store.params, store.terms, store.term_ends, store.nodes, store.starts, store.odd, store.leaves, store.joined, store._known_heads, table, store.folded, store.covered, store._checked, store._exposed, own, closed, seen_now = view.rows[:], view.qudits[:], view.targets[:], view.heads[:], view.params[:], view.terms[:], view.term_ends[:], view.nodes[:], view.starts[:], {**view.odd}, {**view.leaves}, {**self.joined}, {**self._known_heads}, self._head_table, view.folded, view.covered, self._checked, False, {**fields}, self.closed, self.version
        if closed or seen_now != seen or store.covered != len(store.rows) >> 5:
            return _AGAIN
        store._head_table = None if table is None else table[:]
        return own

    def _start(self, seen, node, made, fields, wide):
        """
        `join` of one node to a store without calls, where the node is a _Shared or repeats one: then the
        rows are those of the _Shared, behind the row of the loop.  False, with no change, for others, and _AGAIN as
        in _change.
        """
        leaf, loop = node, None
        if type(node) is tuple:
            if len(node[0]) != 1:
                return False
            leaf, loop = node[0][0], node[1]
        store = leaf.store if type(leaf) is _Shared else None
        if store is None or self.nodes or self.open_loops or self.heads or self.params:
            return False
        own, odd, qudits, targets, terms, term_ends, heads, params, folded = store.rows[:], {**store.odd}, store.qudits[:], store.targets[:], store.terms[:], store.term_ends[:], store.heads[:], store.params[:], store.folded
        count = len(own) >> 5
        if loop is None:
            rows = own
        else:
            if count >= _MAX_ROWS:
                return False
            rows = bytearray(_ROW.pack(_LOOP_GATE, 0, 0, loop, _SHARED_ROUNDS, count))
            rows += own
            odd = {row + 1: odd[row] for row in odd}
        after, layout, derived = seen + 1, self.layout + 1, {}
        joined = {id(leaf): (array("i", range(len(heads) or 1)).tobytes(), 0, 0)}
        nodes, starts, leaves, covered, folded = [node], [0], {id(leaf): leaf}, len(rows) >> 5, loop is not None or folded
        if self.version == seen: self.rows, self.odd, self.qudits, self.targets, self.heads, self.params, self.terms, self.term_ends, self.joined, self.nodes, self.starts, self.leaves, self.covered, self.folded, self._cache, self._bare, self._derived, self._checked, self.layout, self.version = rows, odd, qudits, targets, heads, params, terms, term_ends, joined, nodes, starts, leaves, covered, folded, None, None, derived, made, layout, after; fields["num_qudits"] = wide; return True      # noqa: E701, E702
        return _AGAIN

    def repeat(self, times: int, fields=None, marks=None, since=None):
        """
        Repeats the calls of this store `times` >= 1 times, in its place.  False, with no change, if the
        list has been made or the calls would be too many for a loop.  `fields`, the __dict__ of a circuit, takes
        `marks`, new values of keys that it has, in the same step.  With `since`, a pair (version, length of `rows`),
        None if the store is another one by now, as when this has to change it first.
        """
        return self._change(self._repeat_now, times, {} if fields is None else fields, {} if marks is None else marks, since)

    def _repeat_now(self, seen, times, fields, marks, since):
        made = _SHARED_MADE[0]
        if not self._cover():
            return False
        self._refold()
        seen, rows, nodes, old = self.version, self.rows, (*self.nodes,), {**self.odd}
        count = len(rows) >> 5
        if self.closed or self.pending or self.short is not None or self.covered != count:
            return _AGAIN
        if since is not None and since != (seen, len(rows)):
            return None
        if times == 1 or not nodes:
            return True
        if count >= _MAX_ROWS or times * _node_rows(nodes) >= 2 ** 62:
            return False
        # All rows become the body of a loop.
        loop = bytearray(_ROW.pack(_LOOP_GATE, 0, 0, times, _SHARED_ROUNDS, count))
        loop += rows
        odd, kept, starts, derived = {row + 1: old[row] for row in old}, [(nodes, times)], [0], {}
        covered, after, layout = count + 1, seen + 1, self.layout + 1
        if self.version == seen: self.rows, self.odd, self.nodes, self.starts, self.covered, self.folded, self._cache, self._bare, self._derived, self._checked, self.layout, self.version = loop, odd, kept, starts, covered, True, None, None, derived, made, layout, after; fields |= marks; return True      # noqa: E701, E702
        return _AGAIN

    def _put(self, node, stores, scope) -> bool:
        """
        Appends the rows of a node, in a store from _tail.  `scope` is the row at which the numbering of records starts: 0, or
        the first row of the body of the loop with shared rounds around it.  False if the store that it is the tail of
        has changed, and then the tail is of no use.
        """
        count = len(self.rows) >> 5
        end = _ROW.unpack_from(self.rows, 32 * count - 32)[2] if count else 0
        store = stores[id(node)] if type(node) is _Shared else None
        # The lookbacks of a text's loops count from the start of its own circuit.
        wrapped = store is not None and store.folded and count != scope and bool(store.term_ends)
        if store is None or wrapped:
            self.folded = True
            self._extend("rows", 32 * count, _ROW.pack(_LOOP_GATE, 0, end, 1 if wrapped else node[1], _SHARED_ROUNDS, 0))
        if store is None:
            for child in node[0]:
                if not self._put(child, stores, count + 1):
                    return False
        else:
            native, key, (owner, seen) = _native_store(), id(node), self.behind
            put = _OperationStore._put_calls if native is None else native.store_put_calls
            known = self.joined.get(key, owner.joined.get(key))
            # It writes behind the last row that the tail knows, so not once the store itself has another one.
            if owner.version == seen: known = put(self, store, known)      # noqa: E701, E702
            else: return False      # noqa: E701, E702
            self.joined[key] = known
        if store is None or wrapped:
            row = _ROW.unpack_from(self.rows, 32 * count)
            _ROW.pack_into(self.rows, 32 * count, *row[:5], (len(self.rows) >> 5) - count - 1)
        return True

    def _put_calls(self, store, known):
        """
        Appends the rows of another store, with the objects they hold.  Returns `known`, to be given again
        for the same store: the heads of its rows here, its first slot of params and first block of terms.
        """
        from ._tls import np
        count = len(self.rows) >> 5
        end = _ROW.unpack_from(self.rows, 32 * count - 32)[2] if count else 0
        if known is None:
            heads = [self._head_at(head) for head in store.heads]
            blocks = len(self.term_ends) >> 3
            pairs = _INT64.unpack_from(self.term_ends, 8 * blocks - 8)[0] if blocks else 0
            while True:
                slot = len(self.params)
                if not self.params[slot:]: self.params += store.params; break      # noqa: E701, E702
            known = (np.array(heads or [0], dtype=np.int32).tobytes(), slot, blocks)
            self._extend("terms", 16 * pairs, store.terms)
            ends = np.frombuffer(bytes(store.term_ends), dtype=np.int64) + pairs
            self._extend("term_ends", 8 * blocks, ends.tobytes())
        heads, slot, block = known
        rows = np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE).copy()
        calls = rows["gate"] != _LOOP_GATE
        rows["head"][calls] = np.frombuffer(heads, dtype=np.int32)[rows["head"][calls]]
        param = rows["param"]
        param[calls & (param >= 0)] += slot
        param[calls & (param <= -2)] -= block
        rows["end"] += end
        first = len(self.rows) >> 5
        self._extend("qudits", 8 * end, store.qudits)
        self._extend("targets", 8 * end, store.targets)
        odd = {**store.odd}
        self.odd.update({first + row: odd[row] for row in odd})
        self.folded = self.folded or store.folded
        self._extend("rows", 32 * first, rows.tobytes())
        return known

    def _unfold(self) -> None:
        """
        Writes the loops out, for the code that reads the calls one by one, and keeps the arrays with the
        loops in `short`.  Each round has rows of its own, and params dicts of its own unless the rounds
        share their instructions.  Raises without a change for a loop that is still open and for more
        rows or operations than a store can hold.
        """
        if self.folded:
            self._change(self._unfold_now)

    def _unfold_now(self, seen):
        if not self.folded:
            return
        if self.open_loops:
            raise ValueError("a loop of the circuit is not closed")
        if self.pending:
            self._pack()
        if self.short is not None:
            self._refold()
        native, seen, folded, odd, old_params, old_qudits, old_targets, old_sums, was = _native_store(), self.version, self.rows, self.odd, self.params, self.qudits, self.targets, (self.terms, self.term_ends), (self.covered, self.taken)
        if not self.folded or self.short is not None or self.pending:
            return _AGAIN
        # The rows for `short` as they are before the params are copied: another thread can give a row its dict
        # meanwhile, which is no change, and that row then has a slot that the copy of params lacks.
        kept, old_odd, made = folded[:], {**odd}, None
        if native is not None:
            if self.version == seen: made = native.store_unfold(self, self.covered, self.taken)      # noqa: E701, E702
            if made is None:
                return _AGAIN
            return self._written_out(seen, kept, *made)
        from ._tls import np
        rows = np.frombuffer(kept, dtype=_ROW_TYPE)
        gates, ends = rows["gate"].tolist(), rows["end"].tolist()
        repetitions, bodies, loop_kinds = rows["param"].tolist(), rows["body"].tolist(), rows["kind"].tolist()
        starts = np.concatenate(([0], rows["end"][:-1]))
        sizes = rows["end"] - starts
        # M and M_X leave one record per qudit, and no other gate does (RESET, which MR names, does not).
        measured = np.where((rows["gate"] == 14) | (rows["gate"] == 15), sizes, 0)
        for row in old_odd:
            block = old_odd[row]
            measured[row] = len(block[0]) if block[2] in (14, 15) else 0
        # The rows in the order they run: per loop that is not finished its last row, its repetitions,
        # the pieces of its body, their size and whether its rounds share their instructions, the first
        # entry being the circuit itself.  A piece holds the row of each call, the number of its copy
        # (calls that share their instructions have the same), and the number of records before it
        # from which its lookbacks count, or -1 while that depends on what is around it.
        stack = [(len(gates) - 1, 1, [], [0, 0], True)]
        row = 0
        while True:
            while len(stack) > 1 and row > stack[-1][0]:
                _, times, pieces, (number, operands), shared = stack.pop()
                outer = stack[-1]
                outer[3][0] += times * number
                outer[3][1] += times * operands
                if outer[3][0] > _MAX_ROWS or outer[3][1] >= 2 ** 60:
                    raise OverflowError("the loops of the circuit hold too many operations to write them out")
                if times and number:
                    outer[2].append(self._rounds(pieces, times, shared, measured))
            if row >= len(gates):
                break
            if gates[row] == _LOOP_GATE:
                stack.append((row + bodies[row], repetitions[row], [], [0, 0], bool(loop_kinds[row] & _SHARED_ROUNDS)))
                row += 1
                continue
            first, last = row, min(stack[-1][0] + 1, len(gates))
            while row < last and gates[row] != _LOOP_GATE:
                row += 1
            stack[-1][2].append((np.arange(first, row), np.zeros(row - first, dtype=np.int64),
                                 np.full(row - first, -1, dtype=np.int64)))
            stack[-1][3][0] += row - first
            stack[-1][3][1] += ends[row - 1] - (ends[first - 1] if first else 0)
        pieces = stack[0][2] or [(np.zeros(0, dtype=np.int64),) * 3]
        order, copies, before = self._rounds(pieces, 1, True, measured)
        counts = sizes[order]
        new = rows[order]
        new["end"] = np.cumsum(counts)
        # Entry k of the new operands is entry k + shift of the old ones, with one shift per row.
        entries = np.repeat(starts[order] - (new["end"] - counts), counts)
        entries += np.arange(len(entries))
        qudits = bytearray(np.frombuffer(bytes(old_qudits), dtype=np.int64)[entries].tobytes())
        targets = bytearray(np.frombuffer(bytes(old_targets), dtype=np.int64)[entries].tobytes())
        params, odd = old_params[:], {}
        made = {}
        slots, kinds = new["param"], new["kind"]
        for at in np.flatnonzero(kinds & _ODD_ROW).tolist():
            block = old_odd[int(order[at])]
            key = (id(block), int(copies[at]))
            if key not in made:
                if key[1]:
                    # A round has lists and a dict of its own, as the calls written out would.
                    block = (*(list(x) if type(x) is list else x for x in block[:4]),
                             dict(block[4]) if type(block[4]) is dict else block[4], *block[5:])
                made[key] = block
            odd[at] = made[key]
        # A params value that is a dict belongs to one copy of the call: the others get a dict each.
        dicts = [slot for slot, value in enumerate(params) if type(value) is dict]
        if dicts:
            made.clear()
            plain = (kinds & _ODD_ROW == 0) & (copies != 0)
            for at in np.flatnonzero(np.isin(slots, dicts) & plain).tolist():
                key = (int(slots[at]), int(copies[at]))
                if key not in made:
                    made[key] = len(params)
                    params.append(dict(params[key[0]]))
                slots[at] = made[key]
        self._check_lookbacks(new, before, *old_sums)
        covered, taken = (int(np.count_nonzero(order < row)) for row in was)
        return self._written_out(seen, kept, bytearray(new.tobytes()), qudits, targets, params, odd, *old_sums, covered, taken)

    def _written_out(self, seen, kept, rows, qudits, targets, params, odd, terms, term_ends, covered, taken):
        """Takes the arrays without loops, and keeps those with them in `short`, with the rows `kept`."""
        count, derived, after, layout = len(rows) >> 5, {}, seen + 1, self.layout + 1
        if self.version == seen: self.short, self.rows, self.qudits, self.targets, self.params, self.odd, self.terms, self.term_ends, self.covered, self.taken, self.folded, self._cache, self._bare, self._derived, self.layout, self.version = (kept, self.qudits, self.targets, self.odd, self.covered, count), rows, qudits, targets, params, odd, terms, term_ends, covered, taken, False, None, None, derived, layout, after; return None      # noqa: E701, E702
        return _AGAIN

    @staticmethod
    def _rounds(pieces, times, shared, measured):
        """The piece (see _unfold) of `times` rounds of these pieces."""
        from ._tls import np
        order, copies, before = pieces[0] if len(pieces) == 1 else map(np.concatenate, zip(*pieces))
        if shared:
            records = measured[order]
            before = np.where(before < 0, np.cumsum(records) - records, before)
        if times > 1:
            number = len(order)
            order, before = np.tile(order, times), np.tile(before, times)
            step = int(copies.max()) + 1
            copies = np.tile(copies, times)
            if not shared:
                copies += np.repeat(np.arange(times, dtype=np.int64) * step, number)
        return order, copies, before

    def _check_lookbacks(self, rows, before, terms, term_ends) -> None:
        """
        Raises if a row marked _RECORD_TERMS of loops written out looks back past the first record of its
        circuit.  `before` is the number of records before each row, from which its lookbacks count.
        """
        from ._tls import np
        at = np.flatnonzero((rows["kind"] & _RECORD_TERMS != 0) & (rows["param"] <= -2) & (rows["kind"] & _ODD_ROW == 0))
        if not len(at):
            return
        before = before[at]
        records = np.frombuffer(bytes(terms), dtype=np.int64)[::2]
        ends = np.frombuffer(bytes(term_ends), dtype=np.int64)
        starts = np.concatenate(([0], ends[:-1]))
        # The furthest lookback of each block, which stands first in it.
        furthest = np.zeros(len(ends), dtype=np.int64)
        some = starts < ends
        furthest[some] = records[starts[some]]
        if (before + furthest[-2 - rows["param"][at]] < 0).any():
            raise ValueError("a sum of records in a loop looks back past the first record of the circuit")

    def _params(self, row: int, layout=None) -> dict:
        """
        The params dict of a plain row: made when first asked, and the same one from then on.  That is no change of
        the store, and a change that has copied the rows before drops it.  Any dict if `layout` is given and is
        another one by now.
        """
        native = _native_store()
        if native is not None:
            if layout is None or self.layout == layout: return native.store_params(self, row)      # noqa: E701, E702
            return _EMPTY
        return _under_lock(_PARAMS_LOCK, self._params_locked, row, layout)

    def _params_locked(self, row, layout):
        while True:
            now, rows, params, heads, terms, ends = self.layout, self.rows, self.params, self.heads, self.terms, self.term_ends
            if layout is not None and now != layout:
                return _EMPTY
            own = rows[32 * row:32 * row + 32]
            _, head, _, slot, _, _ = _ROW.unpack(own)
            if slot == _NO_PARAMS:
                made = {}
            elif slot <= -2:
                block = -2 - slot
                start = _INT64.unpack_from(ends, 8 * block - 8)[0] if block else 0
                stop, = _INT64.unpack_from(ends, 8 * block)
                made = _terms_params(heads[head], array("q", terms[16 * start:16 * stop]))
            else:
                made = params[slot]
                if type(made) is dict:
                    return made
                keys = heads[head][4]
                made = dict(zip(keys, made)) if type(made) is tuple else {keys[0]: made}
            slot_of_new = len(params)
            at, new, place, old = bytearray(_INT64.pack(slot_of_new)), [made], slice(32 * row + 16, 32 * row + 24), own[16:24]
            # Into the arrays that were read: if others have taken their place it is dropped with them.
            if rows[place] == old and not params[slot_of_new:]: params += new; rows[place] = at; return made      # noqa: E701, E702

    def _pass_params(self, layout, count: int) -> list:
        """
        The params of the first `count` calls for the compile passes, which only read them: the dicts of
        _params, but the one dict _EMPTY for the calls without parameters.  Not for a store with odd rows.
        `layout` as in _reads.
        """
        native = _native_store()
        if native is not None:
            if self.layout == layout: return native.store_params_list(self, count)      # noqa: E701, E702
            return []
        slots = [row[3] for row in _ROW.iter_unpack(bytes(self.rows[:32 * count]))]
        return [_EMPTY if slot == _NO_PARAMS else self._params(row, layout) for row, slot in enumerate(slots)]

    @_reads
    def _tuples(self, layout, start: int = 0, stop: int | None = None) -> list:
        """The calls start to stop as in `blocks`, but the arrays stay in charge: the lists are copies."""
        count = self.count()
        stop = count if stop is None else min(stop, count)
        if not self.rows: return self.pending[start:stop]      # noqa: E701, E702
        self._packed()
        native = _native_store()
        if native is not None:
            stop = max(start, stop)
            if self.layout == layout: return native.store_tuples(self, start, stop)      # noqa: E701, E702
            return _AGAIN
        made = []
        now, rows, qudits, targets, heads, odd = self.layout, self.rows, self.qudits, self.targets, self.heads, self.odd
        if now != layout:
            return _AGAIN
        at = _ROW.unpack_from(rows, 32 * start - 32)[2] if start else 0
        for row in range(start, stop):
            gate_id, head, end, _, kind, _ = _ROW.unpack_from(rows, 32 * row)
            if kind & _ODD_ROW:
                made.append(odd[row])
            else:
                gate_data, gate_id, name, gate_name, _, _ = heads[head]
                made.append((array("q", qudits[8 * at:8 * end]).tolist() if kind & 1 else (None,),
                             array("q", targets[8 * at:8 * end]).tolist() if kind & 2 else None,
                             gate_id, kind & (3 | _OWN_VALUES | _OWN_LISTS), self._params(row, layout), gate_data, gate_name.upper(), name))
            at = end
        return made

    def _keep(self, row: int, block=None):
        """The tuple of a call, or `block` in its place, which the store reads the call from from now on."""
        if block is None:
            self._packed()
            rows, odd = self.rows, self.odd
            # Only the row says that `odd` counts: a join that failed can leave an entry there.
            if row in odd and _ROW.unpack_from(rows, 32 * row)[4] & _ODD_ROW:
                return odd[row]
            block, = self._tuples(row, row + 1)
        return self._change(self._keep_now, row, block)

    def _keep_now(self, seen, row, block):
        self._packed()
        seen, rows, odd, after, layout, folded = self.version, self.rows, self.odd, self.version + 1, self.layout + 1, self.folded
        if folded:
            return _AGAIN
        # Only `odd` may need memory in the last line, and it comes first (see _close_loop_now).
        kind, place = bytearray(_INT32.pack(_ROW.unpack_from(rows, 32 * row)[4] | _ODD_ROW)), slice(32 * row + 24, 32 * row + 28)
        short, nodes, starts, covered, leaves, joined = self.short, self.nodes, self.starts, self.covered, self.leaves, self.joined
        if short is not None or row < covered:
            # This call is no longer the one that the loops and the other circuits hold.
            short, nodes, starts, covered, leaves, joined = None, [], [], 0, {}, {}
        if self.version == seen: odd[row] = block; rows[place] = kind; self.short = short; self.nodes = nodes; self.starts = starts; self.covered = covered; self.leaves = leaves; self.joined = joined; self.layout = layout; self.version = after; return block      # noqa: E701, E702
        return _AGAIN

    def _number(self, numbered: dict) -> None:
        """Sets the last field of rows of calls, given by row: the Stim index of an observable plus 1, or 0."""
        self._change(self._number_now, numbered)

    def _number_now(self, seen, numbered):
        rows, after = self.rows[:], self.version + 1
        for row in numbered:
            _INT32.pack_into(rows, 32 * row + 28, numbered[row])
        if self.version == seen: self.rows, self.version, self.short = rows, after, None      # noqa: E701, E702
        else: return _AGAIN      # noqa: E701, E702
        return None

    def flat(self):
        """What sdim._native's readers of a whole store take: the store, or its tuples where it has odd rows."""
        self._packed()
        return self._tuples() if self.odd or _native_store() is None else self

    @_reads
    def params_list(self, layout, count: int) -> list:
        """The params of the first `count` calls, as the compile passes read them (see _pass_params)."""
        cache = self._cache
        if cache is not None and cache[1] is not None and cache[0] >= count and not self.folded and not self.odd:
            return cache[1][3][:count]
        self._packed()
        odd = self.odd
        if not odd:
            return self._pass_params(layout, count)
        return [odd[row][4] if row in odd else self._params(row, layout) for row in range(count)]

    @_reads
    def prefix(self, layout, count: int) -> "_OperationStore":
        """A store of the first `count` calls, sharing the objects they hold but no array."""
        self._packed()
        store = _OperationStore()
        now, store.rows, qudits, targets, store.heads, store.params, store.terms, store.term_ends, odd = self.layout, self.rows[:32 * count], self.qudits, self.targets, self.heads[:], self.params[:], self.terms[:], self.term_ends[:], {**self.odd}
        if now != layout:
            return _AGAIN
        end = _ROW.unpack_from(store.rows, 32 * count - 32)[2] if count else 0
        store.qudits, store.targets = qudits[:8 * end], targets[:8 * end]
        store.odd = {row: odd[row] for row in odd if row < count}
        return store

    def late(self) -> None:
        # The list has been made, or is being made: the calls it was made without go to it, in
        # their order, by whichever of their appends gets here first.
        self._change(self._late_now)

    def _late_now(self, seen):
        if self.made is None:
            return None
        count = self.count()
        seen, taken, held, after = self.version, self.taken, self.made, self.version + 1
        # No list yet when a fork left materialize unfinished: the next read makes it whole.
        if count > taken and held is not None:
            more = _block_instructions(_Calls(self, taken, count))
            if self.made is held and self.taken == taken: held += more; self.taken, self.version = count, after; return None      # noqa: E701, E702
            return _AGAIN
        return None

    def materialize(self, fields: dict) -> list:
        """
        Puts the list of instructions in fields["operations"] (a circuit's __dict__), in place of
        this store, and returns it.  Appends from then on go to the list.  When another thread
        has done so already, returns what is there.
        """
        if self.made is None:
            return self._change(self._materialize_now, fields)
        return self._made_for(fields)

    def _made_for(self, fields) -> list:
        """Install the list made by the first reader, provided the circuit still has this store."""
        return _under_lock(self.lock, self._made_for_locked, fields)

    def _made_for_locked(self, fields):
        if fields.get("operations") is self: fields["operations"] = self.made      # noqa: E701
        return fields.get("operations")

    def _materialize_now(self, seen, fields):
        # Not `closed`: a fork may have copied this store closed by a thread it left behind,
        # before that thread made the list (see _after_fork_in_child).
        if self.made is not None:
            return self._made_for(fields)
        # Closed before the calls are counted: an append after that adds itself with late.
        self.closed = True
        try:
            if self.pending and (self.rows or self.nodes):
                self._pack()
            # The number of calls first: one that is added after that is seen at the end.
            if self.nodes:
                layout, rows, waiting = self.layout, len(self.rows), len(self.pending)
                view = self if self.short is None and not self.pending else self._folded()
                nodes, covered, stop = [*view.nodes], view.covered, len(view.rows) >> 5
                count, whole = rows >> 5, not waiting
                made = _node_instructions(nodes)
                if covered < stop:
                    made += view._slice(covered, stop)._clone().instructions()
            else:
                count = self.count()
                layout, rows, waiting = self.layout, len(self.rows), len(self.pending)
                whole = count == (rows >> 5) + waiting
                made = _block_instructions(_Calls(self, 0, count))
        except BaseException:
            if self.made is None: self.closed = False      # noqa: E701, E702     # loops that cannot be written out
            raise
        if self.made is None and self.layout == layout and whole and not self.rows[rows:] and not self.pending[waiting:]: self.version += 1; fields["operations"] = made; self.made, self.taken = made, count      # noqa: E701, E702
        elif self.made is None: return _AGAIN      # noqa: E701, E702
        return self._made_for(fields)

    def instructions(self) -> list:
        """The CircuitInstructions, made as add_gate would have made them, sharing what it shares."""
        return _block_instructions(_Calls(self, 0, self.count()))

    def listed(self) -> list:
        """
        The list that Circuit.operations would make, with the same objects in it more than once, but made anew and to
        read only: this store keeps its loops, and no circuit that shares its instructions is given them.
        """
        view = self.folded_store()
        if not view.nodes:
            return view._clone().instructions()
        made, stop = _fresh_instructions(view.nodes, {}), len(view.rows) >> 5
        if view.covered < stop:
            made += view._slice(view.covered, stop)._clone().instructions()
        return made

    @_reads
    def block_arrays(self, layout, sums: bool = True):
        """
        (ends, gate ids, kinds) of the blocks as int64 arrays (each block's operations ending at
        its end, from the end of the one before), the params of each block (a list), the number of
        operations, and (qudits, targets) of the operations as int64 arrays (0 where there is
        none).  None if an index does not fit in int64.  Kept until the next append.  With sums
        False, for a pass that reads the params of no detector or observable, the params of those
        held as numbers may be None, and no text is made of them.
        """
        count = self._packed()
        cache = self._cache
        if cache is not None and cache[0] == count:
            return cache[1]
        native, derived = _backend_module()._native(), {}
        if native is not None and self.term_ends and not self.odd and _native_store() is not None:
            bare = self._bare
            if bare is None or bare[0] != count:
                if self.layout == layout and not self.odd and not self.pending: result = native.store_arrays(self, False)      # noqa: E701, E702
                else: return _AGAIN      # noqa: E701, E702
                bare = (len(result[3]), result)
                if self.layout == layout: self._bare, self._derived = bare, derived      # noqa: E701, E702
            if not sums:
                return bare[1]
            count, result = bare
            result = (*result[:3], self._pass_params(layout, count), *result[4:])
            # What _derived holds comes from the arrays, which stay.
            kept = (count, result)
            if self.layout == layout: self._cache, self._bare = kept, None      # noqa: E701, E702
            return result
        if native is not None:
            # The loop below in one pass.  An append by another thread may add a call to it.
            if self.odd or _native_store() is None:
                result = native.store_block_arrays(self._tuples(0, count), count)
            else:
                if self.layout == layout and not self.odd and not self.pending: result = native.store_arrays(self, True)      # noqa: E701, E702
                else: return _AGAIN      # noqa: E701, E702
                count = len(result[3])
            kept = (count, result)
            if self.layout == layout: self._cache, self._derived = kept, derived      # noqa: E701, E702
            return result
        if not self.odd:
            from ._tls import np
            now, rows, qudits, targets = self.layout, self.rows[:32 * count], self.qudits, self.targets
            if now != layout:
                return _AGAIN
            rows = np.frombuffer(bytes(rows), dtype=_ROW_TYPE)
            ends = rows["end"].copy()
            size = int(ends[-1]) if count else 0
            result = (ends, rows["gate"].astype(np.int64), (rows["kind"] & 3).astype(np.int64),
                      self._pass_params(layout, count), size,
                      np.frombuffer(qudits[:8 * size], dtype=np.int64).copy(),
                      np.frombuffer(targets[:8 * size], dtype=np.int64).copy(), ends.tolist())
            kept = (count, result)
            if self.layout == layout: self._cache, self._derived = kept, derived      # noqa: E701, E702
            return result
        blocks = self._tuples(0, count)
        qudits, targets, counts = array("q"), array("q"), array("q")
        gate_ids, kinds, params = array("q"), array("q"), []
        try:
            for block in blocks:
                controls, block_targets, gate_id, kind = block[:4]
                n = len(controls)
                counts.append(n)
                gate_ids.append(gate_id)
                kinds.append(kind & 3)
                params.append(block[4])
                if kind & 1:
                    qudits.extend(controls)
                else:
                    qudits.append(0)
                if kind & 2:
                    targets.extend(block_targets)
                else:
                    targets.frombytes(bytes(8 * n))
        except (OverflowError, TypeError):
            result = None
        else:
            from ._tls import np
            ends = np.cumsum(np.frombuffer(counts, dtype=np.int64)) if count else np.zeros(0, dtype=np.int64)
            result = (ends, np.array(gate_ids, dtype=np.int64), np.array(kinds, dtype=np.int64), params,
                      int(ends[-1]) if count else 0, np.array(qudits, dtype=np.int64),
                      np.array(targets, dtype=np.int64), ends.tolist())
        kept = (count, result)
        if self.layout == layout: self._cache, self._derived = kept, derived      # noqa: E701, E702
        return result

    def _arrays(self):
        result = self.block_arrays()
        if result is None:
            raise OverflowError("a qudit index of the circuit does not fit in int64")
        return result

    def __len__(self):
        native = _native_store()
        if self.folded and not self.odd and not self.pending and native is not None:
            length = native.store_length(self)
            if 0 <= length < 1 << 31:
                return length           # and the loops stay as they are
        arrays = self.block_arrays(False)
        if arrays is not None:
            return arrays[4]
        # An index outside int64: count without the arrays, so callers can fall back to the list.
        return sum(len(block[0]) for block in self._tuples())

    def _instruction(self, index: int, block: int, ends, layout):
        """The instruction at `index`, of the call `block`.  None if `layout` (see _reads) is another one by now."""
        now, rows, odd, heads, all_qudits, all_targets = self.layout, self.rows, self.odd, self.heads, self.qudits, self.targets
        if now != layout:
            return None
        gate_id, head, end, _, kind, numbered = _ROW.unpack_from(rows, 32 * block)
        if kind & _ODD_ROW:
            controls, targets, gate_id, kind, params, gate_data, gate_name, name = odd[block]
            offset = index - (ends[block - 1] if block else 0)
        else:
            gate_data, gate_id, name, gate_name, _, _ = heads[head]
            gate_name, params = gate_name.upper(), self._params(block, layout)
            # The end of the call, in `ends` and in the arrays: an odd row can hold another number of
            # entries there than its tuple does.
            offset = 8 * (index - ends[block] + end)
            controls = _INT64.unpack_from(all_qudits, offset) if kind & 1 else None
            targets = _INT64.unpack_from(all_targets, offset) if kind & 2 else None
            offset = 0
        instruction = CircuitInstruction.__new__(CircuitInstruction)
        instruction.gate_data = gate_data
        instruction.gate_name = gate_name
        instruction.qudit_index = controls[offset] if kind & 1 else None
        instruction.target_index = targets[offset] if kind & 2 else None
        instruction.gate_id = gate_id
        instruction.name = name
        instruction.params = params
        if numbered:
            instruction._stim_index = numbered - 1
        return instruction

    @_reads
    def __getitem__(self, layout, index):
        """
        A new CircuitInstruction equal to the one at index of the list the store would make,
        sharing its objects (params and the others).  For the compile passes that read a few.
        """
        arrays = self._arrays()
        size, ends = arrays[4], arrays[7]
        index = operator.index(index)
        if index < 0:
            index += size
        if not 0 <= index < size:
            raise IndexError("operation index out of range")
        return self._instruction(index, bisect_right(ends, index), ends, layout)

    def __iter__(self):
        return iter(self.instructions())

    def fields(self):
        """
        (gate ids, qudit indices, target indices, qudit is None, target is None) of the
        operations as new NumPy arrays, as `sdim._backend.instruction_fields` reads a list.
        """
        arrays = self._arrays()
        cache = self._cache
        known = cache is not None and cache[1] is arrays
        if not known or len(cache) == 2:
            ends, gate_ids, kinds, _, size, qudits, targets, _ = arrays
            from ._backend import _native
            native = _native()
            columns = None if native is None else native.store_fields(ends, gate_ids, kinds, qudits, targets)
            if columns is None:
                from ._tls import np
                counts = np.diff(ends, prepend=0)
                columns = (np.repeat(gate_ids, counts), qudits, targets, np.repeat((kinds & 1) == 0, counts),
                           np.repeat((kinds & 2) == 0, counts))
            elif not known:
                return columns      # new arrays already
            if known and self._cache is cache:
                self._cache = (*cache, columns)
        else:
            columns = cache[2]
        return tuple(column.copy() for column in columns)

    @_reads
    def heads_at(self, layout, positions) -> list:
        """
        For each of `positions` (valid indices, increasing), the first CircuitInstruction of its
        block, made once per block while the arrays are kept.  Every operation of a block has the
        gate id, name, params and gate data of its first, so a pass that reads only those reads it
        in place of the operation's own.
        """
        from ._tls import np
        arrays = self._arrays()
        ends = arrays[7]
        if self.layout == layout: heads = self._derived.setdefault("heads", {})      # noqa: E701, E702
        else: return _AGAIN      # noqa: E701, E702
        made = []
        for block in np.searchsorted(arrays[0], positions, side="right").tolist():
            head = heads.get(block)
            if head is None:
                head = heads[block] = self._instruction(ends[block - 1] if block else 0, block, ends, layout)
            made.append(head)
        return made

    @_reads
    def instructions_at(self, layout, positions) -> list:
        """
        CircuitInstructions equal to those at positions (a list of valid indices, increasing),
        made a whole block at a time where positions holds all of one.  Each is made once while the
        arrays are kept (until the next append), and given again to later calls: the compile
        passes only read them, as they read the instructions of a circuit's list.
        """
        ends = self._arrays()[7]
        if self.layout == layout: known = self._derived.setdefault("instructions", {})      # noqa: E701, E702
        else: return _AGAIN      # noqa: E701, E702
        made = list(map(known.get, positions))
        if None not in made:
            return made
        made = []
        at, count = 0, len(positions)
        while at < count:
            index = positions[at]
            block = bisect_right(ends, index)
            start = ends[block - 1] if block else 0
            last = at + ends[block] - 1 - start
            if index == start and last < count and positions[last] == ends[block] - 1:
                made.extend(_block_instructions(_Calls(self, block, block + 1, layout)))
                at = last + 1
            else:
                made.append(self._instruction(index, block, ends, layout))
                at += 1
        if self.layout != layout:
            return _AGAIN
        known.update(zip(positions, made))
        return made

    @_reads
    def subset(self, layout, keep) -> "_OperationStore":
        """
        A store of the operations where `keep` (a bool array over the operations) is true, in
        order, each sharing its block's objects as here.  The store for a mask is kept with the
        arrays (until the next append) and given again while nothing has made its list.
        """
        ends, gate_ids, kinds, params, _, qudits, targets, _ = self._arrays()
        if self.layout == layout: subsets = self._derived.setdefault("subsets", {})      # noqa: E701, E702
        else: return _AGAIN      # noqa: E701, E702
        key = keep.tobytes()
        store = subsets.get(key)
        if store is not None and not store.closed:
            return store
        from ._tls import np
        starts = np.concatenate(([0], ends[:-1])) if len(ends) else ends
        counts = np.add.reduceat(keep.astype(np.int64), starts) if len(ends) else ends
        kept = np.flatnonzero(counts)
        new_ends = np.cumsum(counts[kept])
        if self.odd:
            blocks = self._tuples(0, len(ends))
            new = []
            for block, start, count, size in zip(kept.tolist(), starts[kept].tolist(), counts[kept].tolist(),
                                                 (ends - starts)[kept].tolist()):
                if count == size:
                    new.append(blocks[block])
                else:
                    controls, block_targets, *rest = blocks[block]
                    mask = keep[start:start + size].tolist()
                    new.append((list(compress(controls, mask)),
                                None if block_targets is None else list(compress(block_targets, mask)), *rest))
            store = _OperationStore(new)
            # The rows made of tuples would hand out dicts of their own.
            for row, block in enumerate(new):
                store._keep(row, block)
            store._number(dict(enumerate([_ROW.unpack_from(self.rows, 32 * row)[5] for row in kept.tolist()])))
        else:
            store, stop = _OperationStore(), 32 * len(ends)
            now, rows, store.heads, store.params, store.terms, store.term_ends = self.layout, self.rows[:stop], self.heads[:], self.params[:], self.terms[:], self.term_ends[:]
            if now != layout:
                return _AGAIN
            rows = np.frombuffer(bytes(rows), dtype=_ROW_TYPE)[kept]
            rows["end"] = new_ends
            store.rows = bytearray(rows.tobytes())
            store.qudits, store.targets = bytearray(qudits[keep].tobytes()), bytearray(targets[keep].tobytes())
        # Its arrays, read off these ones.
        store._cache = (len(kept), (new_ends, gate_ids[kept], kinds[kept], [params[block] for block in kept.tolist()],
                                   int(new_ends[-1]) if len(kept) else 0, qudits[keep], targets[keep],
                                   new_ends.tolist()))
        if len(subsets) < 4 or key in subsets:
            subsets[key] = store
        return store

    def params_at(self, positions) -> list:
        """The params object of the operations at positions (an int64 array of valid indices)."""
        from ._tls import np
        ends, _, _, params, _, _, _, _ = self._arrays()
        blocks = np.searchsorted(ends, positions, side="right").tolist()
        return [params[block] for block in blocks]

    @_reads
    def __str__(self, layout):
        lines = []
        count = self.count()
        now, rows, all_qudits, all_targets, pending, odd = self.layout, self.rows, self.qudits, self.targets, self.pending, self.odd
        if now != layout:
            return _AGAIN
        if rows and not pending and not odd:
            rows = list(_ROW.iter_unpack(bytes(rows[:32 * count])))
            end = rows[-1][2] if rows else 0
            qudits = array("q", bytes(all_qudits[:8 * end])).tolist()
            targets = array("q", bytes(all_targets[:8 * end])).tolist()
            start = 0
            for row, (gate_id, _, end, _, kind, _) in enumerate(rows):
                if gate_id >= 27:
                    params = self._params(row, layout)
                    text = [_magic_instruction_text(gate_id, qudits[i] if kind & 1 else None,
                                                    targets[i] if kind & 2 else None, params) for i in range(start, end)]
                    if None not in text:
                        lines.extend(text)
                        start = end
                        continue
                if not kind & 1:
                    lines.append(f"{gate_id} None None")
                elif kind & 2:
                    lines.extend([f"{gate_id} {c} {t}" for c, t in zip(qudits[start:end], targets[start:end])])
                else:
                    lines.extend([f"{gate_id} {c} None" for c in qudits[start:end]])
                start = end
            return "\n".join(lines)
        for controls, targets, gate_id, kind, params, *_ in self._tuples():
            if type(gate_id) is int and gate_id >= 27:
                text = [_magic_instruction_text(gate_id, c, t, params)
                        for c, t in zip(controls, repeat(None) if targets is None else targets)]
                if None not in text:
                    lines.extend(text)
                    continue
            if not kind & 1:
                lines.append(f"{gate_id} None None")
            elif kind & 2:
                lines.extend(f"{gate_id} {c} {t}" for c, t in zip(controls, targets))
            else:
                lines.extend(f"{gate_id} {c} None" for c in controls)
        return "\n".join(lines)


# What a store of a text does not have before it is read.
_READ_SLOTS = frozenset(_OperationStore.__slots__) - {"version", "layout", "readers", "taken", "lock", "closed", "made", "kept_core", "unread", "shot_forms"}


def _block_instructions(blocks) -> list:
    """The CircuitInstructions of calls, given as _Calls or as the tuples of a store's `blocks`, in order."""
    native = _native_store()
    if native is not None and type(blocks) is _Calls:
        store, made = blocks.store, None
        if not store.pending and not store.odd and not store.folded and blocks.layout in (None, store.layout): made = native.store_instructions(store, CircuitInstruction, blocks.start, blocks.stop)      # noqa: E701, E702
        if made is not None:
            return made
    made, numbered, ends = [], (), []
    if type(blocks) is _Calls:
        store, start, stop = blocks.store, blocks.start, blocks.stop
        while True:
            calls, layout = list(blocks), store.layout
            # The last field of each row.  Calls in `pending` have none.
            numbered = memoryview(bytes(store.rows[32 * start:32 * stop])).cast("i")[7::8].tolist()
            if store.layout == layout and not store.folded:
                break
        blocks = calls
        if not any(numbered):
            numbered = ()
    for controls, targets, gate_id, kind, params, gate_data, gate_name, name in blocks:
        head = (gate_data, gate_id, name)
        if kind & _OWN_VALUES:
            # As a call per operation would: its own name, dict, and copies of the dicts in it.
            for i in range(len(controls)):
                own = {key: {tuple([*word]): p for word, p in value.items()} if type(value) is dict
                       else value.copy() if kind & _OWN_LISTS and (type(value) is list or type(value).__name__ == "ndarray")
                       else value for key, value in params.items()}
                made.extend(_new_instructions(head, gate_name.upper(), controls[i:i + 1],
                                              None if targets is None else targets[i:i + 1], own))
        else:
            made.extend(_new_instructions(head, gate_name, controls, targets, params))
        if numbered:
            ends.append(len(made))
    for end, number in zip(ends, numbered):
        if number:
            made[end - 1]._stim_index = number - 1
    return made


def operations_of(circuit):
    """
    The operations of a circuit as they are held: the list of `Circuit.operations`, or an
    _OperationStore when that list has not been made yet (reading it would make it).  The list too
    when another circuit has handed out instructions that this one shares.
    """
    try:
        operations = circuit.__dict__.get("operations")
    except AttributeError:      # an object with slots that has the fields of a circuit
        return circuit.operations
    if type(operations) is _OperationStore and operations.unread is None and operations.nodes and operations.exposed():
        return circuit.operations
    return operations


def _open_store(circuit):
    """The circuit's _OperationStore while its instructions have not been made, else None."""
    if type(circuit) is Circuit:
        operations = circuit.__dict__.get("operations")
    else:
        operations = getattr(circuit, "__dict__", {}).get("operations")
    if (type(operations) is _OperationStore and not operations.closed
            and (operations.unread is not None or not (operations.nodes and operations.exposed()))):
        return operations
    return None


def _is_large(store) -> bool:
    """Whether a store, or None, holds loops or so many operations that its arrays are read faster than a list is made."""
    return store is not None and (store.folded or store.short is not None
                                  or len(store.rows) + len(store.qudits) + 32 * len(store.pending) >= 1 << 16)


# The two borders for small circuits with loops. sdim._circuit_noise adds up to 300 gates, the rounds not counted, one by
# one, since to set up its arrays takes about 150 us. A pickle of fewer than 65,536 operations, all rounds counted, is
# the list, so that small circuits keep the bytes that sdim 2.0.2 and older can load.
_FEW_CALLS = 300
_FEW_PICKLED = 65536


def _has_fewer(store, most: int) -> bool:
    """Whether a store of at most 256 rows is sure to have fewer than `most` operations, all rounds counted."""
    if len(store.rows) > 1 << 13:
        return False
    count = sum([len(block[0]) for block in store.pending])
    stack, times, before = [], 1, 0
    for row, (gate, _, end, repetitions, _, body) in enumerate(_ROW.iter_unpack(bytes(store.rows))):
        while stack and row == stack[-1][0]:
            times = stack.pop()[1]
        if gate == _LOOP_GATE:
            stack.append((row + 1 + body, times))
            times *= repetitions
        else:
            count += (end - before) * times
            before = end
        if count >= most:
            return False
    return count < most


def _instructions_of(circuit) -> list:
    """The instructions of a circuit, to read only: those of a large one are made anew, and its loops stay."""
    store = _open_store(circuit)
    if _is_large(store) and not store.open_loops:
        return store.listed()
    return circuit.operations


def _list_of(circuit) -> list:
    """
    `circuit.operations` for sdim's own use, which does not hand the list out or keep it.  Such a list can only grow,
    by add_gate and joins, until `Circuit.operations` gives it to other code and sets `_unread` to False.
    """
    if type(circuit) is not Circuit:        # `operations` may be a property of a subclass
        return circuit.operations
    fields = circuit.__dict__
    held = fields.get("operations")
    if type(held) is _OperationStore:
        # Before the list is made, and without a call after the test, so that a read of it comes later.
        if held.made is None and fields["operations"] is held: circuit._unread = True      # noqa: E701
        held = held.materialize(fields)
    return held


def _is_small(circuit) -> bool:
    """Whether a Circuit has at most _SMALL_CALLS operations, no list or loops yet, and no C++ join."""
    if _native_store() is not None:
        return False
    store, most = circuit.__dict__.get("operations"), _SMALL_CALLS
    if type(store) is not _OperationStore or store.folded or len(store.qudits) > 8 * most:
        return False
    pending = store.pending
    return not pending or (len(pending) <= most
                           and (len(store.qudits) >> 3) + sum([len(block[0]) for block in pending]) <= most)


def _joins_lists(store, other) -> bool:
    """Whether `a += b` joins lists for speed: without sdim._native, where neither holds a loop."""
    more = other.__dict__.get("operations") if type(other) is Circuit else None
    return (_native_store() is None and _SMALL_CALLS >= 0 and not store.folded
            and not (type(more) is _OperationStore and more.folded))


def _nodes_of(circuit):
    """
    The nodes of a Circuit whose instructions have not been made, to join them to those of another (see
    _OperationStore.share), or None where the lists have to be joined.
    """
    if type(circuit) is not Circuit:
        return None
    operations = circuit.__dict__.get("operations")
    return operations.share() if type(operations) is _OperationStore else None


def _copy_of(circuit, gate_data=None):
    """
    A new Circuit with the qudits and the marks of an ancilla of `circuit`, that shares its instructions, or None
    where they have been made.
    """
    operations = circuit.__dict__.get("operations") if type(circuit) is Circuit else None
    if type(operations) is not _OperationStore:
        return None
    made, native = Circuit(circuit.num_qudits, circuit.dimension, None, gate_data), _native_store()
    if (native is not None and native.circuit_again(made.__dict__, circuit.__dict__, _SHARED_MADE[0], _Shared)
            and "_ancilla" not in circuit.__dict__):
        return made             # one without loops
    own = made.__dict__["operations"].start_with(operations, circuit.__dict__)
    if own is None:
        return None
    # Those that the circuit had with these calls: a signal handler can have added a wider one since.
    made.num_qudits = own["num_qudits"]
    if "_ancilla" in own:
        made._ancilla, made._ancilla_uses = own["_ancilla"], own["_ancilla_uses"]
    return made


def _times(repetitions):
    """
    (`repetitions` as an int, the same if the store can repeat its calls that often, else None).  The number is read
    here once.  A list takes or refuses what the store does not: no int, less than 1 or more than sys.maxsize.
    """
    try:
        repetitions = operator.index(repetitions)
    except TypeError:
        return repetitions, None
    return repetitions, repetitions if 1 <= repetitions <= sys.maxsize else None


def has_gate(circuit, names) -> bool:
    """
    Whether an operation of the circuit has one of these gate names (`CircuitInstruction.name`).

    A circuit whose list of operations has not been made yet keeps it unmade if the answer is no: its
    store has each gate name once for all calls that share it, however many calls and loops there are.
    """
    operations = getattr(circuit, "__dict__", {}).get("operations")
    if type(operations) is _OperationStore:
        if operations.held(_absent, operations, names):
            return False
    # Also after a match in the store, which can be in a loop of no rounds.
    return any(op.name in names for op in circuit.operations)


def _absent(operations, names):
    while True:
        seen, held = operations.version, [None]
        # An instruction that joined circuits share can have another name by now, which its object alone has.
        if not operations.closed and not operations.exposed():
            held = [head[2] for head in operations.heads]
            for block in (*operations.odd.values(), *operations.pending):
                held.append(block[7] if type(block) is tuple and len(block) == 8 else None)
        # A signal handler can move the waiting calls to the arrays between two of these reads.
        if operations.version == seen:
            break
    return all(type(name) is str and name not in names for name in held)


# Attribute lookups can re-enter here.  A fork releases it in the child (see _after_fork_in_child).
_RUN_LOCK_MADE = RLock()


def _run_lock_of(circuit):
    """
    circuit._run_lock, made here once for a Circuit that has none: one made without __post_init__
    or __setstate__ (with object.__new__, or by a subclass whose __init__ does not call Circuit's),
    which daa2041 ran as any other.  As __post_init__ makes it: the store's lock, else a new one.
    """
    try:
        return circuit._run_lock
    except AttributeError:
        pass
    return _under_lock(_RUN_LOCK_MADE, _make_run_lock, circuit)


def _make_run_lock(circuit):
    try:
        return circuit._run_lock
    except AttributeError:
        operations = circuit.__dict__.get("operations")
        lock = operations.lock if type(operations) is _OperationStore else RLock()
        object.__setattr__(circuit, "_run_lock", lock)
        return lock


def _append_named(circuit, name, control, target, params):
    _list_of(circuit).append(CircuitInstruction(circuit.gate_data, name, control, target, params=params))


def _append_instruction(circuit, instruction):
    held = circuit.__dict__.get("operations") if type(circuit) is Circuit else None
    if type(held) is not list:      # `_list_of` gives the list itself, so that a short call saves that step
        held = _list_of(circuit)
    held.append(instruction)


def _extend_instructions(circuit, head, name, controls, targets, params):
    held = circuit.__dict__.get("operations") if type(circuit) is Circuit else None
    if type(held) is not list:
        held = _list_of(circuit)
    held.extend(_make_instructions(head, name, controls, targets, params))


@_as_dataclass(init=False, repr=False, eq=False)
class Circuit:
    """
    Represents a quantum circuit.

    This class encapsulates the structure and operations of a quantum circuit,
    including the number of qudits, their dimension, and the sequence of gate operations.

    Attributes:
        num_qudits (int): The number of qudits in the circuit.
        dimension (int): The dimension of each qudit (default is 2 for qubits).
        operations (list): A list of CircuitInstruction objects representing the circuit operations.
        gate_data (GateData): Contains information about available gates.

    Raises:
        ValueError: If num_qudits is less than 1, or dimension is less than 2 or at least 2**31.
        TypeError: If num_qudits or dimension is not an integer (floats and bools are not).
    """
    # Keep synchronization out of vars(), as well as out of pickles and copies.
    # `_unread` is True while no code outside sdim can hold the list of instructions (see sdim._ancilla).
    __slots__ = ("_run_lock", "_unread", "__dict__", "__weakref__")

    num_qudits: int
    dimension: int = 2
    operations: list = None
    gate_data: GateData = None

    @property
    def num_sweep_bits(self) -> int:
        """The sweep values a shot of the circuit takes: one more than the largest index of a SWEEP gate."""
        from ._sweep import num_sweep_values

        return num_sweep_values(self)

    # The methods @dataclass made (see sdim._records).
    def __init__(self, num_qudits: int, dimension: int = 2, operations: list = None, gate_data: GateData = None) -> None:
        self.num_qudits = num_qudits
        self.dimension = dimension
        self.operations = operations
        self.gate_data = gate_data
        self.__post_init__()

    __repr__ = _dataclass_repr("Circuit", ("num_qudits", "dimension", "operations", "gate_data"))
    _eq_of_lists = _dataclass_eq("Circuit", ("num_qudits", "dimension", "operations", "gate_data"))

    def __eq__(self, other):
        if other.__class__ is self.__class__ and type(self).operations is Circuit.operations:
            if self is other:
                return True         # before Python 3.13 _eq_of_lists would write the loops out first
            # Large circuits and those with loops are compared without their instructions, and keep their loops.
            large = [_is_large(_open_store(circuit)) for circuit in (self, other)]
            if any(large):
                if self.num_qudits != other.num_qudits or self.dimension != other.dimension:
                    return False
                same, one, two = None, _open_store(self), _open_store(other)
                if one is not None and two is not None:
                    from ._circuit_equal import equal_calls

                    same = one is two or equal_calls(one.folded_store(), two.folded_store())
                if same is None:
                    same = _instructions_of(self) == _instructions_of(other)
                return same and self.gate_data == other.gate_data
        return self._eq_of_lists(other)

    __hash__ = None

    def __post_init__(self):
        """
        Performs post-initialization checks and setups.
        """
        if self.num_qudits < 1:
            raise ValueError("Number of qudits must be greater than 0")
        if self.dimension < 2:
            raise ValueError("Dimension must be greater than 1")
        if self.dimension >= 2 ** 31:
            # Products of two values mod q must fit in int64 throughout the simulators.
            raise ValueError("Dimension must be less than 2**31")
        # Store Python ints: a NumPy dimension breaks pow(a, -1, d) and overflows in products.
        if type(self.num_qudits) is not int or type(self.dimension) is not int:
            # Floats have no __index__; bools have one, but are not sizes either.
            for name in ("num_qudits", "dimension"):
                value = getattr(self, name)
                if _is_bool(value) or not hasattr(value, "__index__"):
                    raise TypeError(f"{name} must be an integer, not {value!r}")
                setattr(self, name, operator.index(value))
        fields = self.__dict__
        operations = fields["operations"]
        unread = operations.unread if type(operations) is _OperationStore else None
        # Testing an unread store for truth would materialize its arrays, so its object is asked.
        if (unread is None or not unread[1][0].rows()) and not operations:
            operations = fields["operations"] = _OperationStore()
        self._run_lock = operations.lock if type(operations) is _OperationStore else RLock()
        self.gate_data = self.gate_data or GateData(self.dimension)

    def __getstate__(self):
        # The pickle holds the list of instructions, as it always has, but for the large circuits of __reduce_ex__.
        self.operations
        state = self.__dict__
        known = state.get("_ancilla_uses")
        if known is not None and type(known[1]) is tuple:       # without the second list of the instructions
            state = {**state, "_ancilla_uses": (known[0], known[1][0])}
            if _ancilla.ancilla_of(self) is None:
                del state["_ancilla"], state["_ancilla_uses"]
        return state

    def __reduce_ex__(self, protocol):
        """
        For pickle and copy.deepcopy.  A circuit of many operations whose list has not been made is saved as its
        arrays with their loops (see sdim._circuit_pickle), which sdim 2.0.2 and older cannot load.
        """
        cls, store = type(self), _open_store(self)
        plain = (store is not None and cls.__getstate__ is _OWN_STATE[0] and cls.__setstate__ is _OWN_STATE[1]
                 and cls.__reduce__ is object.__reduce__ and cls.operations is Circuit.operations)
        if plain and _is_large(store) and not _has_fewer(store, _FEW_PICKLED):
            from . import _circuit_pickle

            fields = {**self.__dict__}
            form = _circuit_pickle.form_of(store)
            if form is not None and fields.get("operations") is store:
                try:
                    # What cannot be loaded again is saved as the list.
                    _circuit_pickle.store_of(form, self.dimension)
                except ValueError:
                    form = None
            if form is not None:
                fields["operations"] = form
                if "_ancilla_uses" in fields:
                    fields["_ancilla_uses"] = fields["_ancilla_uses"][0], None
                return _circuit_saved_by_sdim_2_1, (cls,), fields
        if plain and (store.folded or store.short is not None) and not store.open_loops:
            # The list goes to the pickle only, and this circuit keeps its loops.
            twin = cls.__new__(cls)
            twin.__dict__.update({**self.__dict__, "operations": store.listed()})
            return object.__reduce_ex__(twin, protocol)
        return super().__reduce_ex__(protocol)

    def __copy__(self):
        """Share the actual instruction list so both circuits see edits through either one."""
        self.operations
        return copy._reconstruct(self, None, *self.__reduce_ex__(4))

    def __setstate__(self, state):
        operations = state.get("operations")
        if self.__dict__.get("operations") is _ARRAYS_FOLLOW or (
                type(operations) is tuple and operations and not isinstance(operations[0], CircuitInstruction)):
            from . import _circuit_pickle

            _circuit_pickle.check_circuit(state)
            state = {**state, "operations": _circuit_pickle.store_of(operations, state["dimension"])}
        # Interned names, as pickle sets them without a __setstate__ (a loaded circuit pickles again
        # to the bytes it did at daa2041, whose Circuit had none).
        self.__dict__.update((sys.intern(k) if type(k) is str else k, v) for k, v in state.items())
        self._run_lock = RLock()
        self._unread = False
        fields = self.__dict__
        known, operations = fields.get("_ancilla_uses"), fields.get("operations")
        if known is not None and type(operations) is list:
            length = known[1] if known[1] == len(operations) else None
            fields["_ancilla_uses"] = known[0], (length, [*operations])

    def add_gate(self, gate_name: str, control: Union[int, List[int], None] = None, target: Union[int, List[int], None] = None, **kwargs):
        """
        Adds gate operation(s) to the circuit.

        A one-qudit gate takes only control, and a list there adds the gate to each qudit.  The
        non-Clifford gates T and T_INV (see sdim.gatedata.t_phase_exponent) need a prime q, and at
        q = 2 T is the qubit T gate; the stabilizer simulators and sdim.dem refuse them, and
        sdim.magic handles them.  CCZ takes three qudits, as a list in control or as
        qudits=(a, b, c).  TPP, SPP and their inverses take a Pauli product such as "X0*Y1", in
        control or as pauli=.  CNOT, CNOT_INV, CZ, CZ_INV and CY take a measurement record such
        as "rec[-1]" as their control, for a Pauli controlled by that record.  A
        two-qudit gate (CNOT, CNOT_INV, CZ, CZ_INV, SWAP, N2) takes both control and target.  When
        one of them is a list, the other qudit is paired with each entry; two lists of the same
        length are paired up in order.  DETECTOR, LOGICAL_OBSERVABLE and TICK take no qudits.
        Qudit indices are stored as Python ints, NumPy integers included.

        Args:
            gate_name (str): The name of the gate to add.
            control (int or List[int], or None, optional): The index or indices of the control qudit(s), or of the qudit(s) of a one-qudit gate.  Only DETECTOR, LOGICAL_OBSERVABLE and TICK are given without one.
            target (int, List[int], or None, optional): The index or indices of the target qudit(s).  Only for two-qudit gates.

        Optional parameters:
            noise_channel (str): Channel type for N1.  Valid channels are "f", "p", and "d" for flip errors, phase errors, and depolarizing noise, respectively.  Defaults to "d", except with pauli_probs.  The older key `channel` is still accepted.
            prob (float): Error probability for N1, and for N2 when no prob_dist is given.  For N2 it is two-qudit depolarizing: with probability prob, a uniformly random non-identity two-qudit Pauli is applied.  Defaults to 0.01, except with pauli_probs.
            prob_dist (List[float]): Probability distribution for a general two-qudit Pauli channel on N2, used instead of prob.  An n-qudit Pauli channel applies powers of Pauli X and Pauli Z to n distinct qudits, which can be written as a tuple of powers (x_1, z_1,   x_2, z_2,   ...,  x_n, z_n).  The j-th entry in the distribution is the probability that the channel applies an n-qudit Pauli corresponding to the j-th tuple in lexicographic order of n-qudit tuples of Pauli powers.  It has q**4 entries, so it is only practical for small q.  sdim.dem.DetectorErrorModel.from_circuit reads one of at most 10**7 entries and keeps its non-zero entries as a table mechanism; pauli_probs gives the same channel at any q.
            pauli_probs (Mapping): A general Pauli channel for N1 or N2, with one probability per Pauli.  It replaces noise_channel and prob on N1 and prob and prob_dist on N2, which cannot be given with it, and those parameters then get no default.  Each key names one non-identity Pauli, or one class of Paulis (a class key, see below).  For N1 a key is a word X^a Z^b such as "X", "X2", "Z3", "XZ", "X2Z" or "X^2Z" (an omitted exponent is 1), or the tuple of exponents (a, b).  For N2 it is two words joined by a comma, with I for the identity on one qudit, such as "Z,Z", "X2Z,I" or "I,Z3", or the tuple (a1, b1, a2, b2) in the (x1, z1, x2, z2) order of prob_dist.  Exponents run from 1 to q - 1 in words and from 0 to q - 1 in tuples, and are never reduced mod q.  sdim.pauli_channel.parse_pauli_key reads the keys and lists the ones it refuses.  A class key writes * in place of the exponents: "X*", "Z*" and "X*Z*" for N1, and two such words or I for N2, such as "Z*,Z*", "X*,I" or "X*Z*,X*Z*" (a caret is allowed, "X^*").  It names the Paulis whose non-zero exponents sit exactly on its starred letters, and its probability is their total, spread uniformly over them: "X*" with probability p applies X^a with probability p / (q - 1) for each a in 1 .. q - 1, and "X*Z*" gives each of its (q - 1)**2 Paulis p / (q - 1)**2.  Its tuple form holds the string "*" on each starred coordinate and 0 on the others, such as ("*", 0) for "X*" and (0, "*", 0, "*") for "Z*,Z*".  A class key cannot mix * with a fixed exponent ("X*Z", "X*,Z") or put * on I, and one mapping holds class keys only or Pauli keys only, since a mixed channel is not uniform on classes.  Class keys are the form of a biased channel at large q: a class costs one entry whatever q is.  sdim.dem.DetectorErrorModel.from_circuit splits a channel of class keys exactly into independent subgroup mechanisms and raises a ValueError that names the gate when no such split exists (a negative rate).  A table that lists every Pauli compiles to an exact table mechanism instead, at small q.  The entries are disjoint outcomes: the gate applies the Pauli of a key with the probability given for it and the identity otherwise.  The probabilities must be finite and not negative, and their exact sum, the probability that the gate applies a non-identity Pauli, must not exceed 1 (a sum above 1 by even 5e-324 is refused).  Two keys for the same Pauli, such as "X" and (1, 0), are refused.  The gate stores the channel as params["pauli_probs"], a dict that maps each Pauli's exponent tuple (a, b) or (a1, b1, a2, b2), as Python ints, to its probability as a Python float, with the keys in sorted order and the zero entries left out.  The keys of class entries are their tuples of 0 and "*", sorted as their 0 / 1 support patterns (Z*, X*, X*Z* for N1).  params holds no other key, and all the gates of one call share it.  When pauli_probs is already such a dict (the params["pauli_probs"] of another gate, say), the gate stores that dict itself, so gates of several calls share one table, as they share a flat prob_dist.  Such a dict that sdim stored recently is not checked again, so passing it back costs the same whatever its number of entries.  Do not change it afterwards: a table changed in place with its number of entries unchanged is still trusted by later add_gate calls and is not checked again by them.  sdim.dem.DetectorErrorModel.from_circuit still checks every stored table.  Such a change can also leave the keys out of sorted order in params and in the write_circuit text.  Otherwise the gate stores a new dict.  The cost is linear in the number of entries and does not grow with q.  pauli_probs=None is the same as leaving it out.  sdim.dem.DetectorErrorModel.from_circuit compiles a table of Pauli keys into a table mechanism, and a table of class keys into its exact split into at most 3 (N1) or 15 (N2) subgroup mechanisms.  Program.simulate runs them on every path: the gate fires with the sum of the entries and then applies each listed Pauli with its share of that sum.  A class entry is picked the same way, and then each starred exponent is drawn uniformly from 1 .. q - 1, exactly at every q below 2**31, at a cost that does not depend on q.  sdim.dem_legacy does not support them and raises a ValueError for them.
            a (int): The scalar of MUL, which maps |j> to |a j mod q>.  Required.  It must be an integer coprime to the dimension q; only a mod q matters, so negative values and values of at least q are fine.  scalar is another name for it.

        Returns:
            None: The operation(s) are appended to this circuit in place.

        Raises:
            ValueError: If the input combination is invalid: a two-qudit gate without both a control
                and a target, a one-qudit gate without a qudit or with a target, the same qudit
                twice, None in a list of qudits, an unknown parameter, an invalid parameter value
                (such as a MUL scalar that is not an integer coprime to q or an invalid pauli_probs),
                or pauli_probs together with another parameter of the channel.  Also for T or T_INV
                (alias T_DAG) unless q is prime.
            TypeError: If a qudit index is not an integer.
        """
        if _append_known(self, gate_name, control, target, kwargs):
            return
        if (type(control) is str or type(target) is str) and self._takes_text(gate_name):
            # A measurement record (CNOT rec[-1] 3) or a Pauli product (TPP X0*Y1).
            self._add_text_gate(gate_name, control, target, kwargs)
            return
        fields = self.__dict__
        operations = fields.get("operations")
        # Lists of Python ints for uniform processing (see _qudit_list).  A list is converted here,
        # and handed to _qudit_list only when that fails, for its error.  A one-dimensional NumPy
        # integer array is converted in one step (see _exact_array_qudit_list), to the same ints.
        if control is None:
            has_control = False
        else:
            has_control = True
            if type(control) is int:
                control = [control]
            elif type(control) is list:
                try:
                    converted = [*map(_index, control)]
                except TypeError:
                    # _qudit_list raises the error, outside this block: inside it, the error would
                    # carry this one as its __context__ and print the traceback twice.
                    converted = None
                if converted is None and any(type(c) is str for c in control) and self._takes_text(gate_name):
                    self._add_text_gate(gate_name, control, target, kwargs)
                    return
                control = _qudit_list(control, "control") if converted is None else converted
            else:
                control = _exact_array_qudit_list(control, "control")
        if target is None:
            has_target = False
        else:
            has_target = True
            if type(target) is int:
                target = [target]
            elif type(target) is list:
                try:
                    converted = [*map(_index, target)]
                except TypeError:
                    converted = None
                if converted is None and any(type(t) is str for t in target) and self._takes_text(gate_name):
                    self._add_text_gate(gate_name, control, target, kwargs)
                    return
                target = _qudit_list(target, "target") if converted is None else converted
            else:
                target = _exact_array_qudit_list(target, "target")

        gate_data = fields["gate_data"]
        if type(operations) is _OperationStore and type(gate_name) is str and type(self) is Circuit:
            # A call like one checked before (see _known_call) skips _check_gate.
            key = (gate_name, control is None, target is None, *kwargs)
            known = _known_call(gate_data, key, kwargs, self.dimension) if _make_instructions is _new_instructions else None
            if known is not None:
                kwargs, gate_name_upper, gate_id, name = known
                if not has_control:
                    control = (None,)
                elif has_target:
                    if len(control) == 1:
                        control = control * len(target)
                    elif len(target) == 1:
                        target = target * len(control)
                    elif len(control) != len(target):
                        raise ValueError("Invalid combination of control and target qubits")
                    if any(map(operator.eq, control, target)):
                        raise ValueError(f"{name} needs two different qudits.")
                if control:
                    operations.append((control, target, gate_id, (control[0] is not None) | (target is not None) << 1,
                                       kwargs, gate_data, gate_name_upper, name))
                return
            before = tuple(kwargs.items())
        else:
            key = None
        gate_name_upper, primary_name = self._check_gate(gate_name, has_control, has_target, kwargs)
        if primary_name == "CCZ" and has_control:
            # CCZ a b c: the qudits in groups of three, one gate per group (see _add_ccz).
            self._add_ccz(gate_name, control, **kwargs)
            return

        if not has_control:
            if not has_target:
                # DETECTOR, LOGICAL_OBSERVABLE and TICK: one instruction without qudits.
                control = (None,)
            else:
                # A target without a control.  The arity check has refused every known gate of
                # one or two qudits, so this fails as it always has, on len(None).
                len(control)
        elif has_target:
            # Generate all combinations of control and target qubits
            if len(control) == 1:
                control = control * len(target)
            elif len(target) == 1:
                target = target * len(control)
            elif len(control) != len(target):
                raise ValueError("Invalid combination of control and target qubits")

            if any(map(operator.eq, control, target)):
                raise ValueError(f"{primary_name} needs two different qudits.")

        if type(gate_data) is not GateData or _lookups_replaced(gate_data):
            # A subclass, or a replaced get_gate_id or get_gate_name, may answer in its own way,
            # every time, and the instructions made before one of them raises stay in the circuit.
            for c, t in zip(control, repeat(None) if target is None else target):
                _under_lock(_run_lock_of(self), _append_named, self, gate_name_upper, c, t, kwargs)
            return
        if not control:
            return
        # What CircuitInstruction.__post_init__ looks up, the same for every instruction of the call.
        gate_id = gate_data.get_gate_id(gate_name_upper)
        if gate_id is None:
            raise ValueError(f"Gate {gate_name_upper} not found")
        head = (gate_data, gate_id, gate_data.get_gate_name(gate_id))
        if key is not None:
            _remember_call(key, before, kwargs, gate_data, gate_name_upper, primary_name, gate_id, head[2])
        if type(operations) is _OperationStore and _make_instructions is _new_instructions:
            operations.append((control, target, gate_id, (control[0] is not None) | (target is not None) << 1,
                               kwargs, gate_data, gate_name_upper, head[2]))
            return
        if len(control) == 1:
            # One instruction (DETECTOR, TICK, M on one qudit, ...): no list to make.
            gate_data, gate_id, name = head
            instruction = CircuitInstruction.__new__(CircuitInstruction)
            instruction.gate_data = gate_data
            instruction.gate_name = gate_name_upper
            instruction.qudit_index = control[0]
            instruction.target_index = None if target is None else target[0]
            instruction.gate_id = gate_id
            instruction.name = name
            instruction.params = kwargs
            _under_lock(_run_lock_of(self), _append_instruction, self, instruction)
        else:
            _under_lock(_run_lock_of(self), _extend_instructions, self, head, gate_name_upper, control, target, kwargs)

    def _check_gate(self, gate_name, has_control: bool, has_target: bool, kwargs: dict):
        """
        The checks of add_gate that do not look at the qudit indices, run once per call.

        Fills in the parameter defaults and stores the canonical form of a pauli_probs table in
        kwargs, in place.

        Args:
            gate_name (str): The gate name as given.
            has_control (bool): Whether a control qudit (or list of them) is given.
            has_target (bool): Whether a target qudit (or list of them) is given.
            kwargs (dict): The gate parameters, changed in place.

        Returns:
            tuple: The gate name in upper case and the primary name it resolves to.

        Raises:
            ValueError: As add_gate, for the arity of the gate, T or T_INV at a dimension that is
                not an odd prime, and unknown or invalid parameters.
        """
        if gatedata._TAGS and "tag" in kwargs:
            tag = kwargs.pop("tag")
            if type(tag) is not str:
                raise ValueError(f"{gate_name} tag must be text, not {tag!r}.")
            names = self._check_gate(gate_name, has_control, has_target, kwargs)
            if tag:
                kwargs["tag"] = tag
            return names
        gate_name_upper = gate_name.upper()
        primary_name = self.gate_data.aliasMap.get(gate_name_upper, gate_name_upper)
        gate = self.gate_data.gateMap.get(primary_name)
        if primary_name == OBSERVABLE_PART or primary_name == "LOGICAL_OBSERVABLE":
            if gatedata._OBSERVABLE_PARTS and not (has_control or has_target) and (
                    primary_name == OBSERVABLE_PART or "index" in kwargs or "pauli" in kwargs):
                from ._observables import part_params
                params = part_params(self, kwargs)
                kwargs.clear()
                kwargs.update(params)
                return OBSERVABLE_PART, OBSERVABLE_PART
            if primary_name == OBSERVABLE_PART:
                raise ValueError(f"Gate {gate_name_upper} not found")

        # A missing qudit used to be stored as None, which the frame sampler read as the last
        # qudit and the tableau could not apply.  A target given to a one-qudit gate was silently
        # ignored.
        if gate and gate.arg_count == 1:
            if has_target:
                raise ValueError(f"{primary_name} acts on one qudit and takes no target; "
                                 "to apply it to several qudits, give them as a list.")
            if not has_control:
                raise ValueError(f"{primary_name} acts on one qudit: give its qudit, or a list of qudits.")
        elif gate and gate.arg_count == 2 and not (has_control and has_target):
            raise ValueError(f"{primary_name} acts on two qudits: give both a control and a target qudit.")

        # T, T_INV and the other gates that only sdim.magic runs exist only for prime q, q = 2
        # included (see sdim.gatedata.t_phase_exponent).
        if primary_name in _MAGIC_GATES:
            _check_t_dimension(self.dimension, primary_name)
            if gate and gate.arg_count != 1 and primary_name in _GATE_PARAMS:
                self._check_magic_gate(primary_name, has_control, has_target, kwargs)
        elif primary_name in IDENTITY_ERRORS:
            if not gatedata._IDENTITY_ERRORS:
                raise ValueError(f"Gate {gate_name_upper} not found")
            self._check_identity_error(primary_name, has_control, has_target, kwargs)
        elif primary_name == SWEEP:
            if not gatedata._SWEEP_VALUES:
                raise ValueError(f"Gate {gate_name_upper} not found")
            self._check_sweep(has_control, has_target, kwargs)
        elif primary_name in _SKIPPED_ANNOTATIONS:
            self._check_annotation(primary_name, has_control, has_target, kwargs)

        # Gates other than N1, N2 and MUL (H, CNOT, M, TICK, DETECTOR, ...): of the code below, only
        # the defaults apply to them.
        if primary_name not in _GATE_PARAMS:
            if gate and gate.defaults:
                for key, value in gate.defaults.items():
                    kwargs.setdefault(key, value)
            return gate_name_upper, primary_name

        # Accept the older N1 parameter name.  This has to happen before the defaults are filled in,
        # otherwise the default noise_channel would shadow it.
        if primary_name == "N1" and "channel" in kwargs and "noise_channel" not in kwargs:
            kwargs["noise_channel"] = kwargs.pop("channel")

        # pauli_probs gives the whole channel of N1 or N2, so the defaults of the other channel
        # parameters are not filled in, and giving one of them too is an error.
        pauli_probs = None
        if "pauli_probs" in kwargs and primary_name in ("N1", "N2"):
            if kwargs["pauli_probs"] is None:
                del kwargs["pauli_probs"]
            else:
                pauli_probs = kwargs["pauli_probs"]
                others = sorted(_GATE_PARAMS[primary_name] - {"pauli_probs"})
                conflicts = [key for key in others if key in kwargs]
                if conflicts:
                    raise ValueError(f"{primary_name} pauli_probs cannot be combined with {' or '.join(conflicts)}. "
                                     f"pauli_probs gives the whole channel, so leave out {' and '.join(others)}.")

        if gate and gate.defaults and pauli_probs is None:
            for key, value in gate.defaults.items():
                kwargs.setdefault(key, value)

        allowed = _GATE_PARAMS.get(primary_name)
        if allowed is not None and set(kwargs) - allowed:
            raise ValueError(f"{primary_name} does not take {sorted(set(kwargs) - allowed)}; "
                             f"its parameters are {sorted(allowed)}.")

        if pauli_probs is not None:
            # The stored form described in the docstring, which the simulators and sdim.dem read.
            kwargs["pauli_probs"] = _reuse_or_canonical(pauli_probs, self.dimension, gate.arg_count,
                                                        f"{primary_name} pauli_probs")
        elif primary_name == "N1":
            if kwargs["noise_channel"] not in ("d", "f", "p"):
                raise ValueError(f"N1 noise_channel must be 'd', 'f' or 'p', not {kwargs['noise_channel']!r}.")
            if not 0.0 <= float(kwargs["prob"]) <= 1.0:
                raise ValueError(f"N1 prob must be between 0 and 1, not {kwargs['prob']}.")
        elif primary_name == "N2" and kwargs.get("prob_dist") is None:
            if not 0.0 <= float(kwargs["prob"]) <= 1.0:
                raise ValueError(f"N2 prob must be between 0 and 1, not {kwargs['prob']}.")
        elif primary_name == "N2":
            # Same checks (and messages) as the simulators.  A (q, q, q, q) array is accepted and
            # stored flat, in the (x1, z1, x2, z2) lexicographic order the simulators use.
            from .program import _prob_dist_cdf
            from ._tls import np
            dist = np.asarray(kwargs["prob_dist"], dtype=float)
            if dist.ndim != 1:
                # Flat inputs are stored as given, so gates sharing one distribution keep sharing it.
                kwargs["prob_dist"] = dist = dist.reshape(-1)
            _prob_dist_cdf(dist, self.dimension)
        elif primary_name == "MUL":
            # The simulators read the scalar as int(a) % q and need it to be invertible mod q.
            scalar = kwargs.get("a", kwargs.get("scalar"))
            if scalar is None:
                raise ValueError("MUL needs its scalar, as a= (or scalar=).")
            try:
                value = int(scalar)
            except (TypeError, ValueError, OverflowError):
                value = None
            # int() would truncate 2.5 to 2.  Text such as "2" is fine, the simulators call int() too.
            if value is None or (not isinstance(scalar, str) and value != scalar):
                raise ValueError(f"MUL scalar must be an integer, not {scalar!r}.")
            if math.gcd(value % self.dimension, self.dimension) != 1:
                raise ValueError(f"MUL scalar {scalar} is not coprime with the dimension {self.dimension}.")

        return gate_name_upper, primary_name

    def _check_magic_gate(self, primary_name: str, has_control: bool, has_target: bool, kwargs: dict) -> None:
        """
        The checks of _check_gate for CCZ, TPP, TPP_INV, SPP, SPP_INV and FEEDBACK, whose qudits or
        Pauli product are parameters.  Stores the parameters in their canonical form, in place:
        a CCZ's "qudits" as a tuple of three distinct ints in [0, num_qudits), a Pauli product as
        its canonical text (sdim.gatedata.parse_pauli_product), and a FEEDBACK's "rec" as an int.

        Raises:
            ValueError: For qudits given in the wrong place, a missing or unknown parameter, or an
                invalid value.
        """
        allowed = _GATE_PARAMS[primary_name]
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"{primary_name} does not take {sorted(unknown)}; its parameters are {sorted(allowed)}.")
        missing = sorted(allowed - set(kwargs))
        if primary_name == "CCZ":
            if has_target or (has_control and kwargs) or (not has_control and not kwargs):
                raise ValueError("CCZ acts on three qudits: give them as a list, add_gate('CCZ', [a, b, c]) (a list of "
                                 "3 k qudits adds k gates), or as qudits=(a, b, c).")
            if not has_control:
                try:
                    qudits = tuple(map(_index, kwargs["qudits"]))
                except TypeError:
                    raise ValueError(f"CCZ qudits must be three qudit indices, not {kwargs['qudits']!r}.") from None
                n = self.num_qudits
                if len(qudits) != 3 or any(not -n <= q < n for q in qudits):
                    raise ValueError(f"CCZ qudits must be three qudit indices of the circuit's {n} qudits, "
                                     f"not {kwargs['qudits']!r}.")
                qudits = tuple(q + n if q < 0 else q for q in qudits)
                if len(set(qudits)) != 3:
                    raise ValueError(f"CCZ needs three different qudits, not {qudits}.")
                kwargs["qudits"] = qudits
            return
        if primary_name == "FEEDBACK":
            if not has_control or has_target or missing:
                raise ValueError("FEEDBACK is a Pauli controlled by a measurement record: write it as "
                                 "add_gate('CNOT', 'rec[-1]', qudit) (or CNOT_INV, CZ, CZ_INV, CY), or give its qudit "
                                 "with rec= and pauli= ('X', 'X_INV', 'Z', 'Z_INV' or 'Y').")
            record = kwargs["rec"]
            if _is_bool(record) or not hasattr(record, "__index__"):
                raise ValueError(f"FEEDBACK rec must be an integer record index, not {record!r}.")
            kwargs["rec"] = _index(record)
            if kwargs["pauli"] not in FEEDBACK_GATE_OF_PAULI:
                raise ValueError(f"FEEDBACK pauli must be one of {sorted(FEEDBACK_GATE_OF_PAULI)}, "
                                 f"not {kwargs['pauli']!r}.")
            return
        # TPP, TPP_INV, SPP, SPP_INV
        if has_control or has_target or missing:
            raise ValueError(f"{primary_name} acts on the qudits of its Pauli product: give the product, as in "
                             f"add_gate('{primary_name}', 'X0*Y1*Z2') or add_gate('{primary_name}', pauli='X0*Y1*Z2').")
        kwargs["pauli"] = parse_pauli_product(kwargs["pauli"], self.dimension, self.num_qudits).text

    def _check_sweep(self, has_control: bool, has_target: bool, kwargs: dict) -> None:
        """The checks of SWEEP: "index" counts the sweep values from 0, and "pauli" is one of FEEDBACK's."""
        from ._sweep import MAX_SWEEP
        if not has_control or has_target or set(kwargs) != _GATE_PARAMS[SWEEP]:
            raise ValueError("SWEEP takes the index of its sweep value and its Pauli: "
                             "add_gate('SWEEP', qudit, index=0, pauli='X').")
        index, pauli = kwargs["index"], kwargs["pauli"]
        if _is_bool(index) or not hasattr(index, "__index__") or not 0 <= _index(index) < MAX_SWEEP:
            raise ValueError(f"SWEEP index must be an integer in 0 .. {MAX_SWEEP - 1}, not {index!r}.")
        if pauli not in FEEDBACK_PAULI_NAMES.values():
            raise ValueError(f"SWEEP pauli must be one of {list(FEEDBACK_PAULI_NAMES.values())}, not {pauli!r}.")
        kwargs["index"] = _index(index)

    def _check_identity_error(self, name: str, has_control: bool, has_target: bool, kwargs: dict) -> None:
        """The checks of I_ERROR and II_ERROR (see _identity_error), which store the parameters in place."""
        if has_control or has_target or "qudits" not in kwargs or set(kwargs) - _GATE_PARAMS[name]:
            raise ValueError(f"{name} takes its qudits and numbers as parameters: "
                             f"add_gate('{name}', qudits=[0, 1], args=[0.1]).")
        params = _identity_error(name, kwargs["qudits"], kwargs.get("args") or (), self.num_qudits)
        kwargs.clear()
        kwargs.update(params)

    def _check_annotation(self, primary_name: str, has_control: bool, has_target: bool, kwargs: dict) -> None:
        """
        The checks of OUTPUT_QUBITS (params "name", a word, and "qudits", distinct qudits of the
        circuit, stored as a tuple of ints in [0, num_qudits)), DECISION (params "index", a
        non-negative int, and "rec", a record index or the text rec[k], stored as an int) and
        PAULI_EXPECTATION (params "index", "pauli", a product such as "X0*Z1^2", and "expr", a record
        expression such as "rec[-1] + 2*rec[-2]", "" when it is left out).

        Raises:
            ValueError: For qudits given as arguments, a missing or unknown parameter, or an
                invalid value.
        """
        allowed = _GATE_PARAMS[primary_name]
        if primary_name == "PAULI_EXPECTATION":
            kwargs.setdefault("expr", "")
        if has_control or has_target or set(kwargs) != allowed:
            raise ValueError(f"{primary_name} is an annotation without qudit arguments; give its parameters "
                             f"{sorted(allowed)}, as in " + ("add_gate('OUTPUT_QUBITS', name='out', qudits=[0, 1])."
                                                            if primary_name == "OUTPUT_QUBITS" else
                                                            "add_gate('DECISION', index=0, rec=-1)."
                                                            if primary_name == "DECISION" else
                                                            "add_gate('PAULI_EXPECTATION', index=0, pauli='X0*Z1')."))
        if primary_name == "OUTPUT_QUBITS":
            name = kwargs["name"]
            if type(name) is not str or not name or any(c.isspace() for c in name):
                raise ValueError(f"OUTPUT_QUBITS name must be a word without spaces, not {name!r}.")
            try:
                qudits = kwargs["qudits"]
                integer = _numpy_type("integer")
                single = isinstance(qudits, int) or (integer is not None and isinstance(qudits, integer))
                qudits = tuple(map(_index, [qudits] if single else qudits))
            except TypeError:
                raise ValueError(f"OUTPUT_QUBITS qudits must be qudit indices, not {kwargs['qudits']!r}.") from None
            n = self.num_qudits
            if any(not -n <= q < n for q in qudits):
                raise ValueError(f"OUTPUT_QUBITS qudits must be qudits of the circuit's {n} qudits, not {qudits}.")
            qudits = tuple(q + n if q < 0 else q for q in qudits)
            if len(set(qudits)) != len(qudits):
                raise ValueError(f"OUTPUT_QUBITS names a qudit twice: {qudits}.")
            kwargs["qudits"] = qudits
            return
        index = kwargs["index"]
        if _is_bool(index) or not hasattr(index, "__index__") or _index(index) < 0:
            raise ValueError(f"{primary_name} index must be a non-negative integer, not {index!r}.")
        kwargs["index"] = _index(index)
        if primary_name == "PAULI_EXPECTATION":
            from ._magic_expectations import parse_pauli

            if not parse_pauli(kwargs["pauli"], self.dimension, self.num_qudits):
                raise ValueError(f"PAULI_EXPECTATION pauli {kwargs['pauli']!r} is the identity.")
            kwargs["pauli"] = "".join(kwargs["pauli"].split())
            if type(kwargs["expr"]) is not str:
                raise ValueError(f"PAULI_EXPECTATION expr must be a record expression such as 'rec[-1]', not {kwargs['expr']!r}.")
            return
        record = kwargs["rec"]
        if type(record) is str:
            parsed = _record_index(record)
            if parsed is None:
                raise ValueError(f"DECISION rec must be a record index or rec[k], not {record!r}.")
            record = parsed
        elif _is_bool(record) or not hasattr(record, "__index__"):
            raise ValueError(f"DECISION rec must be a record index or rec[k], not {record!r}.")
        kwargs["rec"] = _index(record)

    def _add_ccz(self, gate_name: str, qudits: list, **tag) -> None:
        """Adds CCZ on each group of three of the qudits, in order, as add_gate('CCZ', qudits=group)."""
        if len(qudits) % 3:
            raise ValueError(f"CCZ acts on three qudits, and {len(qudits)} qudits do not split into groups of three.")
        for i in range(0, len(qudits), 3):
            self.add_gate(gate_name, qudits=tuple(qudits[i:i + 3]), **tag)

    def _takes_text(self, gate_name) -> bool:
        """
        Whether the gate takes text in place of qudits: a Pauli product (TPP, TPP_INV, SPP,
        SPP_INV) or a measurement record (CNOT, CNOT_INV, CZ, CZ_INV, CY).  Any other gate given
        text raises the TypeError of a qudit index that is not an integer, as it always has.
        """
        if type(gate_name) is not str:
            return False
        name_upper = gate_name.upper()
        primary = self.gate_data.aliasMap.get(name_upper, name_upper)
        return primary in PAULI_PRODUCT_GATES or primary in FEEDBACK_PAULIS or name_upper in FEEDBACK_PAULIS

    def _add_text_gate(self, gate_name: str, control, target, kwargs: dict) -> None:
        """
        Adds a gate whose control or target is given as text: a Pauli product of TPP, TPP_INV, SPP
        or SPP_INV (add_gate('TPP', 'X0*Y1'), or a list of products, one gate each), or a
        measurement record rec[k] that controls a Pauli (add_gate('CNOT', 'rec[-1]', 3)).

        A record control makes a FEEDBACK gate on the target qudit: CNOT (alias CX) applies X^m,
        CNOT_INV X^-m, CZ Z^m, CZ_INV Z^-m and CY the Weyl operator Y^m, with m the recorded value in
        Z_q.  CZ and CZ_INV take the record on either side.  Records and qudits pair up as the
        qudits of a two-qudit gate do: one with each entry of a list, or two lists in order.

        Raises:
            ValueError: For text that is neither, a record on the wrong side, a gate that takes no
                record, or a mix of records and qudits on one side.
        """
        name_upper = gate_name.upper() if type(gate_name) is str else gate_name
        primary = self.gate_data.aliasMap.get(name_upper, name_upper)
        if primary in PAULI_PRODUCT_GATES:
            if target is not None or "pauli" in kwargs:
                raise ValueError(f"{primary} takes one Pauli product: add_gate('{primary}', 'X0*Y1*Z2').")
            products = [control] if type(control) is str else list(control)
            if not products or any(type(p) is not str for p in products):
                raise ValueError(f"{primary} takes Pauli products as text, such as 'X0*Y1*Z2', not {control!r}.")
            for product in products:
                self.add_gate(gate_name, pauli=product, **kwargs)
            return

        def side(value, what):
            # (records, qudits) of one side: a list of record indices or of ints, or None.
            if value is None:
                return None, None
            items = [value] if type(value) is str or not isinstance(value, (list, tuple)) else list(value)
            if any(type(v) is str for v in items):
                records = [_record_index(v) if type(v) is str else None for v in items]
                if None in records:
                    bad = next(v for v, r in zip(items, records) if r is None)
                    if type(bad) is str:
                        raise TypeError(f"{primary} {what} {bad!r} is neither a qudit index nor a measurement record "
                                        "rec[k] such as rec[-1].")
                    raise ValueError(f"{primary} {what} {bad!r}: records and qudits cannot be mixed on one side.")
                return records, None
            return None, value

        control_records, control_qudits = side(control, "control")
        target_records, target_qudits = side(target, "target")
        if primary not in FEEDBACK_PAULIS and name_upper not in FEEDBACK_PAULIS:
            raise ValueError(f"{primary} takes qudit indices, not {control if control_records or control_qudits is None else target!r}. "
                             "A measurement record controls CNOT, CNOT_INV, CZ, CZ_INV and CY only "
                             "(add_gate('CNOT', 'rec[-1]', 3)), and text names the Pauli product of TPP and SPP.")
        pauli_gate = primary if primary in FEEDBACK_PAULIS else name_upper
        tag = {"tag": kwargs.pop("tag")} if gatedata._TAGS and "tag" in kwargs else {}
        if kwargs:
            raise ValueError(f"{pauli_gate} with a measurement record takes no parameters, not {sorted(kwargs)}.")
        if control_records is not None and target_records is not None:
            raise ValueError(f"{pauli_gate} takes one measurement record and one qudit, not two records.")
        if target_records is not None:
            if pauli_gate not in ("CZ", "CZ_INV"):
                raise ValueError(f"{pauli_gate} takes its measurement record as the control: "
                                 f"add_gate('{pauli_gate}', 'rec[-1]', qudit).")
            records, qudits = target_records, control_qudits
        else:
            records, qudits = control_records, target_qudits
        if qudits is None:
            raise ValueError(f"{pauli_gate} with a measurement record needs the qudit it acts on: "
                             f"add_gate('{pauli_gate}', 'rec[-1]', qudit).")
        qudits = _qudit_list(qudits, "target")
        if len(records) == 1:
            records = records * len(qudits)
        elif len(qudits) == 1:
            qudits = qudits * len(records)
        elif len(records) != len(qudits):
            raise ValueError("Invalid combination of control and target qubits")
        pauli = FEEDBACK_PAULI_NAMES[pauli_gate]
        start = 0
        while start < len(records):
            end = start + 1
            while end < len(records) and records[end] == records[start]:
                end += 1
            self.add_gate("FEEDBACK", qudits[start:end], rec=records[start], pauli=pauli, **tag)
            start = end

    @contextmanager
    def building(self):
        """
        Yields this circuit without changing the process-wide garbage collector.

        The block is optional: gates are appended immediately, just as outside it.

        Example:
            circuit = Circuit(3, 3)
            with circuit.building():
                for _ in range(1000):
                    circuit.add_gate("CNOT", 0, [1, 2])

        Returns:
            contextlib.AbstractContextManager: A context manager whose value is this circuit.
        """
        yield self

    def add_gates(self, gate_name: str, control=None, target=None, **kwargs):
        """
        Adds many gates of one kind in one call.  The bulk form of add_gate.

        The arguments mean what they mean for add_gate, and the operations appended are equal,
        one for one, to those add_gate(gate_name, control, target, **kwargs) appends.  The
        difference is the cost per gate.  The gate name and the parameters are checked once, by
        Circuit.add_gate on a scratch circuit, and the instructions are then copied from that one
        checked instruction.  The qudit indices are checked for every gate.

        All instructions of one call share one params dict, as they do for add_gate with a list.

        Args:
            gate_name (str): The name of the gate to add.
            control (int, iterable of int, or None): The control qudits, or the qudits of a
                one-qudit gate.  A one-dimensional NumPy integer array is read directly.
            target (int, iterable of int, or None): The target qudits of a two-qudit gate.  One
                qudit on either side is paired with each entry of the other, and two lists of the
                same length are paired up in order.
            **kwargs: The gate parameters, as for add_gate.

        Returns:
            None: The operations are appended to this circuit in place.

        Raises:
            ValueError: In the cases where add_gate raises it, with the same message: an unknown
                gate, a missing or surplus qudit argument, an unknown or invalid parameter, lists
                that cannot be paired, the same qudit twice in a pair, or None in a list of qudits.
            TypeError: If a qudit index is not an integer.
        """
        if _append_known(self, gate_name, control, target, kwargs):
            return
        if ((type(control) is str or type(target) is str
                or (type(control) is list and any(type(c) is str for c in control))
                or (type(target) is list and any(type(t) is str for t in target)))
                and self._takes_text(gate_name)):
            # A measurement record or a Pauli product: add_gate makes these gates.
            self.add_gate(gate_name, control, target, **kwargs)
            return
        fields = self.__dict__
        operations = fields.get("operations")
        controls = _bulk_qudit_list(control, "control")
        targets = _bulk_qudit_list(target, "target")
        if (controls is not None and not controls) or (targets is not None and not targets):
            # An empty list adds nothing.  add_gate still checks the rest of the call.
            self.add_gate(gate_name, controls, targets, **kwargs)
            return

        gate_data = fields["gate_data"]
        key = None
        if type(operations) is _OperationStore and type(gate_name) is str and type(self) is Circuit:
            # A call like one checked before (see _known_call) skips _check_gate.
            key = (gate_name, controls is None, targets is None, *kwargs)
            known = _known_call(gate_data, key, kwargs, self.dimension) if _make_instructions is _new_instructions else None
            if known is not None:
                kwargs, gate_name_upper, gate_id, name = known
                if controls is None:
                    controls = (None,)
                elif targets is not None:
                    if len(controls) == 1:
                        controls = controls * len(targets)
                    elif len(targets) == 1:
                        targets = targets * len(controls)
                    elif len(controls) != len(targets):
                        raise ValueError("Invalid combination of control and target qubits")
                    if any(map(operator.eq, controls, targets)):
                        raise ValueError(f"{name} needs two different qudits.")
                operations.append((controls, targets, gate_id, (controls[0] is not None) | (targets is not None) << 1,
                                   kwargs, gate_data, gate_name_upper, name))
                return
            before = tuple(kwargs.items())

        name_upper = gate_name.upper()
        if gate_data.aliasMap.get(name_upper, name_upper) == "CCZ" and controls is not None:
            # One gate per group of three qudits, each with its own parameters (see add_gate).
            self.add_gate(gate_name, controls, targets, **kwargs)
            return
        if gate_data.aliasMap.get(name_upper, name_upper) not in gate_data.gateMap:
            # An unknown gate.  add_gate reports a pairing or repeated-qudit error before it
            # reports the name, and adds nothing when there are no qudits, so it decides.
            self.add_gate(gate_name, controls, targets, **kwargs)
            return

        if type(gate_data) is GateData:
            # The checks of add_gate, run once, with its errors: of the qudits it only looks at
            # whether they are given (a pair of distinct ones is checked below).
            has_control, has_target = controls is not None, targets is not None
            gate_name_upper, primary_name = self._check_gate(gate_name, has_control, has_target, kwargs)
            if has_target and not has_control:
                len(None)       # add_gate's TypeError for a target without a control
            gate_id = gate_data.get_gate_id(gate_name_upper)
            if gate_id is None:
                raise ValueError(f"Gate {gate_name_upper} not found")
            head = (gate_data, gate_id, gate_data.get_gate_name(gate_id))
            params = kwargs
            if key is not None:
                _remember_call(key, before, kwargs, gate_data, gate_name_upper, primary_name, gate_id, head[2])
        else:
            # The existing checks, run once.  Qudits 0 and 1 stand in for the real ones: add_gate
            # looks at a qudit only to tell whether it is given and whether a pair repeats one.
            probe = Circuit(2, self.dimension, None, gate_data)
            probe.add_gate(gate_name, None if controls is None else 0,
                           None if targets is None else 1, **kwargs)
            template = probe.operations[0]
            head = (template.gate_data, template.gate_id, template.name)
            gate_name_upper, params = template.gate_name, template.params

        if controls is None:
            # A gate without qudits (DETECTOR, LOGICAL_OBSERVABLE, TICK).  add_gate refuses a
            # target without a control, so the checks above have already raised in that case.
            controls = (None,)
        elif targets is not None:
            if len(controls) == 1:
                controls = controls * len(targets)
            elif len(targets) == 1:
                targets = targets * len(controls)
            elif len(controls) != len(targets):
                raise ValueError("Invalid combination of control and target qubits")
            if any(map(operator.eq, controls, targets)):
                raise ValueError(f"{head[2]} needs two different qudits.")

        if type(operations) is _OperationStore and _make_instructions is _new_instructions:
            operations.append((controls, targets, head[1], (controls[0] is not None) | (targets is not None) << 1,
                               params, head[0], gate_name_upper, head[2]))
            return
        if controls[0] is not None and targets is None:
            targets = [None] * len(controls)
        # The fields in add_gate's order, so the pickles are those of the instructions it makes.
        _under_lock(_run_lock_of(self), _extend_instructions, self, head, gate_name_upper, controls, targets, params)

    def without_noise(self) -> "Circuit":
        """
        A copy of the circuit without its noise gates (`N1`, `N2`), as Stim's and xtim's
        `Circuit.without_noise`. The other instructions are kept in order.

        Returns:
            Circuit: A new circuit of the same dimension and qudit count.
        """
        from ._magic_tools import without_noise
        return without_noise(self)

    def copy(self) -> "Circuit":
        """
        A new circuit with the same qudits, dimension, gate data and instructions, as xtim's and
        Stim's `Circuit.copy`. Adding gates to either circuit leaves the other unchanged.

        Returns:
            Circuit: The copy.
        """
        made = None if _is_small(self) else _copy_of(self, self.gate_data)
        if made is None:
            operations = _list_of(self)
            # In one line, so that all of it is of the same calls (see _copy_of).
            calls, width, fields = [*operations], self.num_qudits, {**self.__dict__}
            made = Circuit(width, self.dimension, calls, self.gate_data)
            if "_ancilla" in fields:
                made._ancilla, made._ancilla_uses, made._unread = fields["_ancilla"], fields["_ancilla_uses"], True
        return made

    def __mul__(self, repetitions:int):
        """
        Replicates the circuit by the specified number of times.

        Every copy keeps its records rec[-k]. LOGICAL_OBSERVABLEs are counted as in `c1 + c2`.

        Args:
            repetitions (int): The number of times to replicate the circuit.

        Returns:
            Circuit: A new Circuit object with the replicated operations and this circuit's gate data
                (no operations for repetitions <= 0, as for lists).  This circuit is unchanged.
        """
        repetitions, times = _times(repetitions)
        if "_ancilla" in self.__dict__:
            new = None if times is None or type(self) is not Circuit else _ancilla.repeat(self, times, False)
            if new is not None:
                return new
            fields = self.__dict__
            while True:
                operations, known = _list_of(self), fields.get("_ancilla_uses")
                length, index = len(operations), _ancilla.ancilla_of(self)
                # In one line, and only if no signal handler or thread has added calls since the uses were counted.
                if fields.get("_ancilla_uses") is known and not operations[length:]: calls, width = operations * repetitions, self.num_qudits; break      # noqa: E701, E702
            new = Circuit(width, self.dimension, calls, self.gate_data)
            if new.operations and index is not None:
                new._unread = True
                _ancilla.mark(new, index, known[0] * repetitions)
            return new
        made = None if times is None or _is_small(self) else _copy_of(self, self.gate_data)
        if made is not None and made.__dict__["operations"].repeat(times):
            return made
        operations = self.operations
        # In one line, so that the width is that of these calls (see _copy_of).
        calls, width = operations * repetitions, self.num_qudits
        return Circuit(width, self.dimension, calls, self.gate_data)
    
    __rmul__ = __mul__

    def __imul__(self, repetitions:int):
        """
        Replicates the circuit in place.

        Args:
            repetitions (int): The number of times to replicate the circuit.

        Returns:
            Circuit: This Circuit object, with its operations replicated.
        """
        repetitions, times = _times(repetitions)
        if "_ancilla" in self.__dict__:
            if times is not None and type(self) is Circuit and _ancilla.repeat(self, times, True) is not None:
                return self
            fields = self.__dict__
            while True:
                operations, known, marks = _list_of(self), fields.get("_ancilla_uses"), {}
                unread = _ancilla.is_unread(self)
                length, held = len(operations), None if unread else [*operations]
                index = _ancilla.ancilla_of(self, grown=True)
                if index is not None and type(repetitions) is int:
                    if held is not None:
                        held *= repetitions
                    marks = {"_ancilla_uses": (known[0] * repetitions, (length * repetitions, held))}
                # In one line, so that no signal handler finds the one without the other, and only if none has added calls.
                if fields.get("_ancilla_uses") is known and self._unread is unread and not operations[length:]: operations *= repetitions; fields |= marks; break      # noqa: E701, E702
            if index is None:
                _ancilla.unmark(self)
            if type(operations) is not list:
                self.operations = operations
            if not operations:
                _ancilla.unmark(self)
            return self
        operations = self.__dict__.get("operations")
        if times is None or type(operations) is not _OperationStore or not operations.repeat(times):
            self.operations *= repetitions
        return self
    
    def __add__(self, other):
        """
        Adds two Circuit objects together.

        The operations of `other` follow those of this circuit unchanged, so both use the same qudits.
        A record rec[-k] counts back from its own place and stays right. An absolute record rec[k],
        k >= 0, still means record k of the whole new circuit. The LOGICAL_OBSERVABLEs of `other` are
        new observables and get the next numbers. Only those that sdim.stim_io.from_stim read with the same
        Stim index in both circuits are one observable, with the records of both.

        A circuit that sdim.stim_io.from_stim read can have an ancilla, its last qudit. When that
        qudit is a data qudit of the other circuit, the ancilla moves to a new last qudit. It is no
        longer an ancilla, and stays where it is, once you have added a gate of your own on it.

        Args:
            other (Circuit): The Circuit object to add to this one.

        Returns:
            Circuit: A new Circuit object with combined operations.

        Raises:
            ValueError: If the dimensions of the two circuits don't match.
        """
        if self.dimension != other.dimension:
            raise ValueError("Cannot add circuits with different dimensions")

        marked = "_ancilla" in getattr(self, "__dict__", ()) or "_ancilla" in getattr(other, "__dict__", ())
        if (not marked and not (_is_small(self) and _is_small(other))
                and (_nodes_of(other) is not None if _native_store() is None else type(operations_of(other)) is _OperationStore)):
            joined = _copy_of(self)
            if joined is not None and joined._join_shared(other):
                _ancilla.unmark(joined)
                return joined
        # In one line each, so that the width is that of these calls (see _copy_of).
        operations = _list_of(self)
        calls, width, fields = [*operations], self.num_qudits, {**self.__dict__}
        if marked:
            new = Circuit(width, self.dimension, calls)
            if "_ancilla" in fields:
                new._ancilla, new._ancilla_uses, new._unread = fields["_ancilla"], fields["_ancilla_uses"], True
            _ancilla.add(new, other)
            return new
        operations = other.operations
        more, others_width = [*operations], other.num_qudits
        return Circuit(max(width, others_width), self.dimension, calls + more)

    def __radd__(self, text):
        """
        Stim circuit text + circuit, as in xtim: the instructions of the text, then those of this circuit.

        `sdim.stim_io.from_stim` reads the text at this circuit's dimension. This circuit's records
        come after those of the text, so an absolute record index rec[k] with k >= 0 in it moves up by
        their number and keeps its meaning. The observables of the text come first.

        Args:
            text (str): The Stim text to put first.

        Returns:
            Circuit: A new circuit.
        """
        if not isinstance(text, str):
            return NotImplemented
        from .stim_io import from_stim

        # The identity on the last qudit keeps the ancilla of the text off the qudits of this circuit.
        first = from_stim(f"I {self.num_qudits - 1}\n{text}", self.dimension)
        records = sum(op.name in ("M", "M_X") for op in first.operations)
        rest = self
        if records:
            rest = Circuit(self.num_qudits, self.dimension)
            for op in self.operations:
                rest.operations.append(_later_records(op, records))
        return first + rest

    def __iadd__(self, other):
        """
        In-place addition of another Circuit object. Records, observables and the ancilla of a
        circuit from sdim.stim_io.from_stim are treated as in `c1 + c2`.

        The operations of `other` are read once, before this circuit changes. So `c += c` adds what
        `c` holds when the addition begins, and not what a signal handler adds to `c` meanwhile.

        In a circuit with an ancilla of `from_stim`, instructions that you have added to `operations`,
        taken away or exchanged are seen here. A field that you set in an instruction that stays in the
        list, as in `c.operations[3].qudit_index = 1`, can be missed, and the ancilla may then reset a
        qudit that you use. Put a new `CircuitInstruction` in its place instead.

        Args:
            other (Circuit): The Circuit object to add to this one.

        Returns:
            Circuit: The modified Circuit object with combined operations.

        Raises:
            ValueError: If the dimensions of the two circuits don't match.
        """
        if "_ancilla" in getattr(self, "__dict__", ()) or "_ancilla" in getattr(other, "__dict__", ()):
            if self.dimension != other.dimension:
                raise ValueError("Cannot add circuits with different dimensions")
            _ancilla.add(self, other)
            return self
        if self._join_shared(other):
            return self
        operations, more = self.operations, other.operations
        more, wide = [*more], other.num_qudits
        # In one line, so that no signal handler finds the one without the other.
        operations += more; self.num_qudits = wide if wide > self.num_qudits else self.num_qudits      # noqa: E702
        return self

    def _join_shared(self, other) -> bool:
        """What __iadd__ does where the instructions of `other` need not be made.  Else False, with no change."""
        native = _native_store()
        if (native is not None and type(self) is Circuit and type(other) is Circuit
                and native.circuit_again(self.__dict__, other.__dict__, _SHARED_MADE[0], _Shared)):
            return True         # one more round of the same circuit, or a plain one behind the others
        if self.dimension != other.dimension:
            raise ValueError("Cannot add circuits with different dimensions")

        # Append operations from other
        fields = self.__dict__
        operations = fields.get("operations")
        if type(operations) is _OperationStore and "num_qudits" in fields and not _joins_lists(operations, other):
            while True:
                width, nodes = other.num_qudits, _nodes_of(other)
                if other.num_qudits == width:       # or a signal handler has added a wider one
                    return nodes is not None and operations.join(nodes, fields, width)
        return False

    def __str__(self):
        """
        Returns a string representation of the circuit.

        Returns:
            str: A string representation of all operations in the circuit.
        """
        operations = operations_of(self)
        if type(operations) is _OperationStore:
            return str(operations)
        return "\n".join(str(op) for op in operations)
    
    def print_gateData(self):
        """
        Prints the gate data associated with this circuit.
        """
        print(self.gate_data)
    
    @classmethod
    def from_operation_list(cls, operation_list, num_qudits, dimension):
        """
        Creates a Circuit object from a list of operations.

        Args:
            operation_list (list): A list of operations, either as tuples (gate name, qudits) or
                CircuitInstructions, which keep their parameters.
            num_qudits (int): The number of qudits in the circuit.
            dimension (int): The dimension of each qudit.

        Returns:
            Circuit: A new Circuit object with the specified operations.

        Raises:
            ValueError: If an unsupported operation type is encountered.
        """
        circuit = cls(num_qudits, dimension)
        indices = []
        for op in operation_list:
            if isinstance(op, tuple):  # If the operation is a tuple (gate, qudits)
                gate_name = op[0]
                qudits = op[1]
                if len(qudits) == 1:
                    circuit.add_gate(gate_name, qudits[0])
                elif len(qudits) == 2:
                    circuit.add_gate(gate_name, qudits[0], qudits[1])
                else:
                    raise ValueError(f"Unsupported number of qudits for gate {gate_name}")
            elif isinstance(op, CircuitInstruction):  # If the operation is a CircuitInstruction
                # With its parameters: MUL's scalar, a noise gate's prob, a detector's expression.
                circuit.add_gate(op.gate_name, op.qudit_index, op.target_index, **(op.params or {}))
            else:
                raise ValueError(f"Unsupported operation type: {type(op)}")
            if getattr(op, "gate_id", None) == 20:
                indices.append(getattr(op, "_stim_index", None))
        if any([k is not None for k in indices]):
            from ._observable_sums import give
            give(circuit, indices)
        return circuit


_OWN_STATE = (Circuit.__getstate__, Circuit.__setstate__)


def _copy_with_operations(circuit, operations):
    """A temporary circuit with replacement instructions. Keep the original's loops when possible."""
    cls = type(circuit)
    fields = circuit.__dict__ if cls is Circuit else None
    if (fields is not None and "_ancilla" not in fields and "_ancilla_uses" not in fields
            and type(fields.get("operations")) is _OperationStore
            and cls.__getstate__ is _OWN_STATE[0] and cls.__setstate__ is _OWN_STATE[1]
            and cls.__reduce__ is object.__reduce__):
        made = cls.__new__(cls)
        made.__dict__.update(fields)
    else:
        made = copy.copy(circuit)
    made.operations = operations
    if type(made) is Circuit and type(operations) is _OperationStore:
        made._run_lock = operations.lock
    return made


# In place of the operations of a circuit that a pickle has started to load, until __setstate__ gets its arrays.
_ARRAYS_FOLLOW = object()


def _circuit_saved_by_sdim_2_1(cls):
    """
    The circuit that a pickle then fills with __setstate__.  Older versions of sdim do not have this function, so they
    stop at its name.  They can read such a circuit from the text of to_stim or write_circuit.
    """
    if not (isinstance(cls, type) and issubclass(cls, Circuit)):
        raise ValueError("the pickle of a circuit is damaged: it is of another class")
    made = object.__new__(cls)
    made.__dict__["operations"] = _ARRAYS_FOLLOW
    return made


def _get_operations(self) -> list:
    fields = self.__dict__
    operations = fields.get("operations")
    if type(operations) is _OperationStore:
        # As in _list_of, which would call this property again for a subclass.
        if operations.made is None and fields["operations"] is operations: self._unread = True      # noqa: E701
        operations = operations.materialize(fields)
    try:
        if self._unread:        # the first read
            _ancilla.hand_out(self, operations)
    except AttributeError:      # not set in an object that object.__new__ made
        pass
    return operations


def _set_operations(self, operations) -> None:
    fields = self.__dict__
    if "_ancilla_uses" in fields:
        self.operations         # so that the mark knows what it was made for
    fields["operations"] = operations
    self._unread = False


# The list of CircuitInstructions.  add_gate and add_gates keep a new circuit's operations in an
# _OperationStore, and the list is made from it when it is first read: from then on the list is
# the circuit's, and changes to it are the circuit's changes, as for any list.
def _del_operations(self) -> None:
    try:
        del self.__dict__["operations"]
    except KeyError:
        raise AttributeError(f"'{type(self).__name__}' object has no attribute 'operations'") from None


Circuit.operations = property(_get_operations, _set_operations, _del_operations, doc=Circuit.__doc__ and
                              "list: The CircuitInstructions of the circuit, in order.")


def _has_loops(circuit) -> bool:
    """Whether `circuit` is a Circuit that keeps loops, which making its list of instructions would end."""
    if type(circuit) is not Circuit:
        return False
    store = circuit.__dict__.get("operations")
    return type(store) is _OperationStore and (store.folded or store.short is not None)


# The repr of a circuit with loops is made from its loops (see sdim._repeat) and leaves it as it is.
def _repr_keeping_loops(method):
    @wraps(method)
    def __repr__(self):
        if _has_loops(self):
            from ._repeat import _listed
            return method(_listed(self))
        return method(self)
    return __repr__


Circuit.__repr__ = _repr_keeping_loops(Circuit.__repr__)


# A forked child has only the thread that called fork, so a lock that another thread held at the
# fork stays held in the child, and the child's next call on that object would wait forever
# (daa2041 had no locks).  At a fork, _before_fork finds the locks of the objects that the other
# threads' sdim frames hold in local variables (every frame that holds one of these locks holds
# its object or circuits there) or that the modules of their frames hold, and the child releases
# those held by a thread it does not have.  A fork also waits while another thread loads a module of
# sdim (see _loads_a_module).  Nothing is recorded or checked outside a fork.
_SDIM_DIRECTORY = os.path.dirname(os.path.abspath(__file__)) + os.sep
_FORK_MODULE_LOCKS = [_RUN_LOCK_MADE, _PARAMS_LOCK, _SHARED_LOCK]   # and sdim.program's
_FORK_FOUND = {}                        # forking thread's ident -> the locks found at its fork
# Looked up at each fork, not kept: the fork handlers live as long as the interpreter, and what this
# module holds would keep sdim.program's globals (and the native objects of its caches) past the
# clearing of modules at exit.
_PACKAGE = __name__.rpartition(".")[0]
_PROGRAM_MODULE = _PACKAGE + ".program"
_IMPORT_FILE = "<frozen importlib._bootstrap>"
_SAME_TEXT = str.__eq__     # a file name can be of a subclass of str, whose own method `==` would call
_LOAD_SECONDS = 1.0     # the longest wait of a fork for a module that another thread loads
_ALL_LOADS = 10         # and for all of them, in the same unit
_FORK_UNTIL = {}        # forking thread's ident -> the end of its wait
_FORK_TRIES = 3         # a signal handler can raise any error in the middle of a look, which is then done again


def _fork_locks_of(value, found: list, nested: bool = False, programs=None) -> None:
    """
    Appends the locks of a store, a circuit, a short list or tuple of them, or a Program.  An entry
    is a lock, or (lock, repair, object): repair(object) runs in the child if the lock was held.
    """
    cls = type(value)
    if cls is _OperationStore:
        found.append((value.lock, _without_readers, value))
    elif issubclass(cls, Circuit):
        operations = dict.get(_CIRCUIT_DICT.__get__(value), "operations")
        if type(operations) is _OperationStore:
            found.append((operations.lock, _without_readers, operations))
        lock = _in_slot(_RUN_LOCK_SLOT, value)
        if lock is not None:
            found.append(lock)
    elif cls is list or cls is tuple:
        if not nested and len(value) <= 64:
            for item in value:
                _fork_locks_of(item, found, True)
    elif programs is not None:
        programs(value, found)      # sdim.program._fork_program_locks


def _in_slot(slot, value):
    """What `value` has in a slot of its class, or None."""
    for _ in range(_FORK_TRIES):
        try:
            return slot.__get__(value)
        except AttributeError:      # not set yet, or from a signal handler
            pass
    return None


def _without_readers(store) -> None:
    # In a forked child, a store whose lock another thread held. That thread also counted itself in `readers` and never
    # leaves there, so without this each call in C++ on the store would go through Python.
    store.readers = 0


_RUN_LOCK_SLOT = Circuit.__dict__["_run_lock"]
_CIRCUIT_DICT = Circuit.__dict__["__dict__"]        # also of a subclass with a `__dict__` of its own


# Samplers keep `lock` in the frame of either helper, or in one of the two calls that inline
# acquisition. Finding the active locks here costs nothing when a sampler is made or used.
_SAMPLER_LOCKS = {"under_lock", "alone_under_lock", "CompiledDemSampler._next_rows", "MagicSampler._or_go_back"}


_CAN_PAUSE = 0x20 | 0x80 | 0x100 | 0x200      # the code flags of generators and coroutines, as in `inspect`


def _frames_of_threads() -> dict:
    """
    {ident: frames} of all threads, from the innermost frame out, as they all are at one moment.

    No other thread runs while this looks. It could leave a frame that the look stands on. In Python 3.11 such a frame, mostly of a
    generator, can then point to a caller in memory that is used for something else by now, and reading it ends the process. In
    every version a generator that is left loses its callers, and one of them may hold a lock. Python lets another thread go on
    only between two instructions. So the one call of dict() does the whole look: it asks for the frames of the
    threads and follows `f_back` from each to None, and all that it calls is written in C.
    """
    asked, known = tee(map(operator.call, (sys._current_frames,)))
    starts = zip(chain.from_iterable(map(operator.methodcaller("values"), asked)))      # (frame,) for each thread
    callers = map(accumulate, map(chain, starts, repeat(repeat("f_back"))), repeat(getattr))
    try:
        return _undisturbed(dict, zip(chain.from_iterable(known), map(list, map(takewhile, repeat(bool), callers))))
    finally:
        del asked, known, starts, callers       # they hold this frame too, and would keep all frames up to the next collection


def _call(call, *args):
    return call(*args)


def _off_inside(call, *args):
    """
    `call(*args)`, which must be written in C, with the garbage collector off from its first step to its last.

    A pause alone doesn't give this. If another thread had switched the collector off first, that thread switches it on again at the
    end of its own pause. So the one call of tuple() looks whether it is off and only then goes on. If it is on, the next turn
    switches it off itself.
    """
    while True:
        is_off = map(operator.not_, map(operator.call, (gc.isenabled,)))
        for result in while_paused(tuple, starmap(call, compress((args,), is_off))):
            return result


# What reads frames runs through the first one, and each call that reads what a running thread can change through the second. Python
# 3.11 can collect garbage whenever something new is made, and the finalizers that this calls let another thread go on in the
# middle of an instruction. Later versions collect between two instructions.
_reading_frames, _undisturbed = (while_paused, _off_inside) if sys.version_info < (3, 12) else (_call, _call)


def _loads_a_module(ident, thread):
    """
    Whether the thread `ident`, with these frames from the innermost out, is loading a module of sdim, or one of Python or NumPy for
    a call of sdim. If so this is its name, or True between two of them. The lock of that module would stay held in a child, whose
    first call that needs it then waits for ever.

    A load of numba or another package doesn't count. It can need a lock that the fork handlers of `logging` or
    `concurrent.futures` have taken by now, and so could not go on, and it can add fork handlers in the middle of the fork.
    What a module of Python imports from elsewhere at its top level is only a try, as `org.python.core` in `pickle` of Python 3.11,
    and counts as a part of that module. Nor does a thread count that waits for a module which another one loads, as that one is
    looked at too.
    """
    load, inner = False, thread[0]
    foreign = 0         # 1 after a module from elsewhere, until the frame that imports it. Then 2 until the name of that frame's module.
    if _SAME_TEXT(_IMPORT_FILE, inner.f_code.co_filename) and inner.f_code.co_name == "acquire":
        if getattr(_undisturbed(getattr, inner, "f_locals").get("self"), "owner", None) not in (None, ident):
            return False
    for frame in thread:
        code = frame.f_code
        if _SAME_TEXT(_IMPORT_FILE, code.co_filename):
            if code.co_name == "_find_and_load":
                full = _undisturbed(getattr, frame, "f_locals").get("name")
                full = str.__str__(full) if issubclass(type(full), str) else ""
                name = full.partition(".")[0]
                python = name in sys.stdlib_module_names
                if name in ("logging", "concurrent") or foreign == 2 and not python:
                    return False
                load = load or full
                if name == _PACKAGE:
                    return load
                foreign = 0 if python or name == "numpy" else 1
        elif foreign == 1:
            if code.co_name != "<module>":
                return False
            foreign = 2
        elif load and not foreign and str.startswith(code.co_filename, _SDIM_DIRECTORY):
            return load
    return not foreign and ident in _LOADING        # about to begin the load, or between two modules of it


def _threads_before_a_fork(me) -> tuple:
    """The frames of all other threads, and what they load if the fork has to wait for one of them, else None."""
    for _ in range(_FORK_TRIES):
        try:
            if len(_undisturbed(sys._current_frames)) == 1:
                return [], None
            threads = _frames_of_threads()
            mine = threads.pop(me)
            loads = [load for ident, thread in threads.items() if (load := _loads_a_module(ident, thread))]
            # In a fork from the inside of a load, such as by a signal handler, the other threads may wait for that load.
            return list(threads.values()), loads if loads and not _loads_a_module(me, mine) else None
        except Exception:
            pass
    return [], None


def _loads_since(me, threads) -> bool:
    """
    Whether another thread has begun to load such a module since the look that found these frames and no such load.

    A thread that still is in the same innermost frame has the same callers, unless the frame is of a generator or coroutine,
    which another caller can have resumed. So mostly nothing else has to be read.
    """
    same = {id(thread[0]) for thread in threads if not thread[0].f_code.co_flags & _CAN_PAUSE}
    if all([id(frame) in same for ident, frame in _undisturbed(sys._current_frames).items() if ident != me]) and not _LOADING:
        return False
    return _threads_before_a_fork(me)[1] is not None


def _before_fork() -> None:
    me = get_ident()
    if me in _FORK_FOUND:       # the second run, see below
        return
    start, last, error = _monotonic(), None, None
    until = _FORK_UNTIL.setdefault(me, start + _LOAD_SECONDS)
    for _ in range(_FORK_TRIES):
        try:
            while True:
                _FORKING.append(me)     # before the look: from here on no other thread takes a lock (see sdim._locks)
                # All frames before anything else is read, which takes longer.
                threads, loads = _reading_frames(_threads_before_a_fork, me)
                if loads != last and until:     # the next module, and no Ctrl+C before
                    last, until = loads, min(_monotonic() + _LOAD_SECONDS, start + _ALL_LOADS * _LOAD_SECONDS)
                if not loads or _monotonic() > until:
                    found = _reading_frames(_locks_of_threads, threads)
                    # A thread can have begun to load a module since the first look.
                    if _monotonic() > until or not _reading_frames(_loads_since, me, threads):
                        break
                _let_go_on(me)          # a module that loads can need a lock of its own
                _sleep(0.0002)
            break
        except Exception as one:        # of a signal handler
            error = one
        except BaseException:           # Ctrl+C ends the wait, also that of the second run
            _FORK_UNTIL[me] = 0.0
            raise
    else:
        try:
            raise error
        finally:
            error = None
    _FORK_FOUND[me] = found
    if error is not None:
        try:
            raise error     # Python reports it and goes on with the fork
        finally:
            error = None    # which would keep the frames of the other threads in a cycle


# The ids of the types of most variables of a module or frame, in which `_fork_locks_of` finds nothing. The types themselves would be
# looked up by their hash, which a metaclass can define.
_WITHOUT_LOCKS = {*map(id, (type(None), bool, int, float, str, dict, set, type, type(sys), type(len), type(_loads_since)))}


def _locks_of_threads(threads) -> list:
    """
    The locks in these frames and in the modules that they belong to, as `_fork_locks_of` lists them. Runs no method of an object
    that isn't of sdim. What fails is looked at again, since the error can be from a signal handler.
    """
    found, namespaces, values = [], set(), []
    left = list(chain.from_iterable(threads))
    for _ in range(_FORK_TRIES):
        frames, left = left, []
        for frame in frames:
            try:
                # Only sdim's locals: before Python 3.13, f_locals keeps a copy alive with the frame.
                if str.startswith(frame.f_code.co_filename, _SDIM_DIRECTORY):
                    local = _undisturbed(getattr, frame, "f_locals")
                    if frame.f_code.co_qualname in _SAMPLER_LOCKS and issubclass(type(lock := local.get("lock")), RLock):
                        found.append(lock)
                    if frame.f_code.co_name == "_under_circuits":
                        for one in local.get("held", ()):       # of any number of circuits
                            if type(one) is _OperationStore:
                                _fork_locks_of(one, found)
                            elif issubclass(type(one), RLock):
                                found.append(one)
                    values.extend(local.values())
                namespace = frame.f_globals
                if id(namespace) not in namespaces:
                    values.extend(dict.values(namespace))
                    namespaces.add(id(namespace))
            except Exception:
                left.append(frame)
    programs = getattr(sys.modules.get(_PROGRAM_MODULE), "_fork_program_locks", None)
    left = list(compress(values, map(operator.not_, map(_WITHOUT_LOCKS.__contains__, map(id, map(type, values))))))
    for _ in range(_FORK_TRIES):
        values, left = left, []
        for value in values:
            try:
                _fork_locks_of(value, found, False, programs)
            except Exception:
                left.append(value)
    return found        # an object that can't be read here is left as it is


def _let_go_on(me) -> None:
    """Ends the time in which no other thread takes a lock."""
    while me in _FORKING:
        try:
            _FORKING.remove(me)
        except ValueError:      # a call that had waited too long has cleared the list
            pass


def _after_fork_in_parent() -> None:
    me = get_ident()
    _FORK_FOUND.pop(me, None)
    _FORK_UNTIL.pop(me, None)
    _let_go_on(me)


def _of_another_thread(lock) -> bool:
    """
    Whether another thread holds a lock that this one doesn't hold, or was just getting it. `repr` calls the second one
    free up to Python 3.13. Nothing is left held for Ctrl+C at any point (see sdim._locks).
    """
    try:
        lock.acquire(False)
    finally:
        try:
            lock.release()
            other = False
        except RuntimeError:
            other = True
    return other


def _after_fork_in_child() -> None:
    found = _FORK_FOUND.get(get_ident(), ())
    _FORKING.clear()
    _LOADING.clear()
    # The locks of threads that the child does not have. This one releases its own itself.
    held = {id(lock): lock for lock in [entry[0] if type(entry) is tuple else entry for entry in (*_FORK_MODULE_LOCKS, *found)]
            if not lock._is_owned() and _of_another_thread(lock)}
    for entry in found:
        if type(entry) is tuple and id(entry[0]) in held:
            for _ in range(_FORK_TRIES):
                try:
                    entry[1](entry[2])  # the object of a call that does not finish in the child
                    break
                except Exception:
                    pass
    for lock in held.values():      # after the repairs, which the second run would skip otherwise
        lock._at_fork_reinit()
    _FORK_FOUND.clear()
    _FORK_UNTIL.clear()


if hasattr(os, "register_at_fork"):
    # Twice, since Python drops what a signal handler raises in there and goes on with the next function. The second run
    # finds nothing to do, unless Ctrl+C has ended the first one.
    for _ in range(2):
        os.register_at_fork(before=_before_fork, after_in_parent=_after_fork_in_parent,
                            after_in_child=_after_fork_in_child)
    del _

# What this module defines, for sdim.stim_io, which can be imported after somebody has replaced a part.
_OWN_PARTS = ((Circuit, gatedata._OWN_PARTS[0][0], _OperationStore, RLock, _new_instructions, _lookups_replaced),
              (Circuit.__init__, Circuit.__post_init__, Circuit.add_gate, Circuit.operations),
              (vars(_OperationStore)["of_text"],))
