"""
Paulis controlled by measurement records (FEEDBACK, written CNOT rec[-1] q) for the frame sampler,
the detectors and the error model, which refuse the gate.  Internal.

`rewrite` turns a circuit with FEEDBACK into one without it.  After M the measured qudit is in the
state of its record, so a gate controlled by that qudit does what the gate controlled by the record
does.  The record is copied to a spare qudit with a SUM when the measured qudit is touched before
its last reader, and after M_X always.  A feedback that sends the qudit just measured back to |0>
becomes a RESET.  `FeedbackProgram` and `detector_error_model` run the rewritten circuit and hide
the spare qudits and the records of the added RESETs.

A circuit that keeps its calls in flat arrays (see native/circuit-store.md) is rewritten in C++ over
those arrays, into a circuit that keeps them too.  The Python pass is the reference: it does every
other circuit, and words every error.
"""

from __future__ import annotations

import copy
import heapq
import random
import re

import numpy as np

from . import _backend
from ._magic_feedback import FEEDBACK_GATE_ID, read
from ._primes import isprime
from .circuit import Circuit, CircuitInstruction, _NO_PARAMS, _ROW_TYPE, _OperationStore
from .gatedata import (FEEDBACK_PAULI_NAMES, FEEDBACK_PAULIS, NON_CLIFFORD_GATE_IDS,
                       MAGIC_ONLY_CLIFFORD_GATE_IDS, _non_clifford_gate_error)
from .program import Program, _FrameCache, _FrameShots, _FrameStream, _PROGRAM_REFUSAL, _measured_rows
from .tableau.tableau_gates import _apply_pauli_powers
from ._observable_sums import one_added_up

_UNITS = {FEEDBACK_PAULI_NAMES[gate]: units for gate, units in FEEDBACK_PAULIS.items()}
_M, _M_X, _RESET = 14, 15, 16
_REFUSED = frozenset(NON_CLIFFORD_GATE_IDS + MAGIC_ONLY_CLIFFORD_GATE_IDS) - {FEEDBACK_GATE_ID}
_TWO_QUDIT = (9, 10, 11, 12, 13, 18)
_REFUSED_BITS = sum(1 << gate for gate in _REFUSED)
# The calls the C++ pass adds, in the order of its enum Added: (gate name, kind).
_ADDED = (("RESET", 1), ("CNOT", 3), ("CNOT_INV", 3), ("CZ", 3), ("CZ_INV", 3), ("H", 1), ("H_INV", 1))


class Rewritten:
    """
    A circuit without FEEDBACK and how it relates to the circuit it came from.

    Attributes:
        circuit (Circuit): The rewritten circuit.  Its first num_qudits qudits are the original's.
        stripped (Circuit): The original with a TICK in the place of each FEEDBACK, made when
            first asked for.
        num_qudits (int): The original's number of qudits.
        kept (np.ndarray): For each record of the rewritten circuit, counting RESET, whether the
            original has it.
        ir_rows (list): For each IR row of the rewritten circuit, the original's row it came from.
        frozen (Circuit): A copy of the original as it was, or None where the Python pass made
            none (see FeedbackProgram).
    """

    def __init__(self, circuit, stripped, num_qudits, kept, ir_rows):
        self.circuit = circuit
        self._stripped = stripped       # a function that makes it
        self.num_qudits = num_qudits
        self.kept = np.asarray(kept, dtype=bool)
        self.ir_rows = ir_rows
        self.frozen = None

    @property
    def stripped(self) -> Circuit:
        if callable(self._stripped):
            self._stripped = self._stripped()
        return self._stripped


def _parse(circuit: Circuit) -> tuple:
    """
    Reads the circuit once.  Later passes go over records, FEEDBACK and the positions found here.

    Returns:
        tuple: The operations; per position the qudits of its gate or noise, counted from 0 (empty
            for FEEDBACK and annotations); per record the position of its M or M_X; per FEEDBACK
            position (record, qudit, x, z) with units x and z in -1, 0 and 1; per position of a
            record or a RESET its gate id; the positions of the identity; the positions that name a
            qudit from the end.
    """
    n, d = circuit.num_qudits, circuit.dimension
    operations = list(circuit.operations)
    used = [()] * len(operations)
    measured, feedback, records, identities, from_end = [], {}, {}, [], []
    for i, instr in enumerate(operations):
        gate = instr.gate_id
        if 1 <= gate <= 18 or gate == 22:
            a = instr.qudit_index
            if not -n <= a < n:
                raise IndexError(f"a gate acts on qudit {a}, but the circuit has {n} qudits")
            if gate in _TWO_QUDIT:
                b = instr.target_index
                if not -n <= b < n:
                    raise IndexError(f"a gate acts on qudit {b}, but the circuit has {n} qudits")
                used[i] = (a % n, b % n)
                if a < 0 or b < 0:
                    from_end.append(i)
            else:
                used[i] = (a % n,)
                if a < 0:
                    from_end.append(i)
                if gate >= _M and gate <= _RESET:
                    records[i] = gate
                    if gate != _RESET:
                        measured.append(i)
        elif gate == FEEDBACK_GATE_ID:
            params = instr.params or {}
            record, a, units = params.get("rec"), instr.qudit_index, _UNITS.get(params.get("pauli"))
            if type(record) is int and record < 0:
                record += len(measured)
            if type(record) is not int or not 0 <= record < len(measured) or units is None or not -n <= a < n:
                # The checks and messages of sdim.magic.
                ops = read(instr, len(measured), n, d)
                record, a = ops[0][1], ops[0][2]
                units = _UNITS[params["pauli"]]
            feedback[i] = (record, a % n, *units)
        elif gate == 0:
            identities.append(i)
        elif gate in _REFUSED:
            raise _non_clifford_gate_error(instr.name, _PROGRAM_REFUSAL, i)
    return operations, used, measured, feedback, records, identities, from_end


def _next_uses(used, measured, feedback) -> list:
    """
    Per record, the position of the first gate, noise or FEEDBACK after its M or M_X that acts on
    the measured qudit, and len(used) where there is none.
    """
    next_use = [len(used)] * len(measured)
    waiting = {}                        # qudit -> the record whose next use is still to come
    record, records = 0, len(measured)
    for i, qudits in enumerate(used):
        for a in (feedback[i][1],) if i in feedback else qudits:
            if a in waiting:
                next_use[waiting.pop(a)] = i
        if record < records and measured[record] == i:
            waiting[qudits[0]] = record
            record += 1
    return next_use


def _find_resets(used, measured, records, feedback, next_use, d: int) -> dict:
    """
    The runs of FEEDBACK that return a qudit just measured with M to |0>: consecutive gates on it
    that read its record and add X^-m, with nothing on the qudit between M and the last of them.

    Returns:
        dict: {position of the last gate of a run: the positions of the run}.
    """
    resets = {}
    for record, at in enumerate(measured):
        i = next_use[record]
        if i not in feedback or records[at] != _M:
            continue
        qudit = used[at][0]
        run, x = [], 0
        while i in feedback and feedback[i][:2] == (record, qudit):
            run.append(i)
            x += feedback[i][2]
            i += 1
        if run and (x + 1) % d == 0:
            resets[run[-1]] = run
    return resets


def _store_of(circuit: Circuit):
    """
    The circuit's flat arrays, if its operations can be read from them, else None.  All reading of
    a store is here and in _rewrite_store.
    """
    store = circuit.__dict__.get("operations")
    if type(store) is not _OperationStore:
        return None
    # A store that has given out instructions it shares may not say what the circuit holds.
    exposed = getattr(store, "exposed", None)
    return None if exposed is not None and exposed() else store


def _copy_store(store: _OperationStore) -> _OperationStore:
    """
    A store with the same calls, which later calls and changes of params do not reach.  For a store
    whose calls are all in its arrays, none of them odd.
    """
    return store.held(_copy_arrays, store)


def _copy_arrays(store):
    copied = _OperationStore()
    copied.rows = store.rows[:]
    copied.qudits = store.qudits[:]
    copied.targets = store.targets[:]
    copied.heads = list(store.heads)
    copied.params = [dict(value) if type(value) is dict else value for value in store.params]
    copied.terms = store.terms[:]
    copied.term_ends = store.term_ends[:]
    return copied


def _circuit_of(num_qudits: int, dimension: int, gate_data, operations) -> Circuit:
    circuit = Circuit(num_qudits, dimension)
    circuit.gate_data = gate_data
    circuit.operations = operations
    return circuit


def _rewrite_arrays(store, native, n, d):
    arrays = store.block_arrays()       # packs the calls and writes loops out
    if arrays is None or store.odd:
        return None
    ends, gates, kinds, params, size, qudits, targets, _ = arrays
    feedback = gates == FEEDBACK_GATE_ID
    if feedback.any() and not isprime(d):
        return None
    made = native.feedback_rewrite(ends, gates, kinds, qudits[:size], targets[:size], params, n, d,
                                   FEEDBACK_GATE_ID, _REFUSED_BITS, _UNITS)
    if made is None:
        return None
    frozen = _copy_arrays(store)
    rows = np.frombuffer(bytes(store.rows[:32 * len(ends)]), dtype=_ROW_TYPE)
    return made, frozen, rows


def _rewrite_store(circuit: Circuit, store: _OperationStore):
    """rewrite() by sdim._native over the store's arrays, or None where the Python pass must do it."""
    native = _backend._native()
    n, d = circuit.num_qudits, circuit.dimension
    if native is None or not hasattr(native, "feedback_rewrite"):
        return None
    held = store.held(_rewrite_arrays, store, native, n, d)
    if held is None:
        return None
    made, frozen, rows = held
    source, new_ends, new_qudits, new_targets, ir_rows, kept, spares = made
    gate_data = circuit.gate_data
    out = _OperationStore()
    out.heads = list(frozen.heads)
    added = np.zeros(len(_ADDED), dtype=_ROW_TYPE)
    for row, (name, kind) in zip(added, _ADDED):
        gate_id = gate_data.get_gate_id(name)
        row["gate"], row["head"], row["param"], row["kind"] = gate_id, len(out.heads), _NO_PARAMS, kind
        out.heads.append((gate_data, gate_id, gate_data.get_gate_name(gate_id), name, (), ()))
    new_rows = np.empty(len(source), dtype=_ROW_TYPE)
    copied = source >= 0
    new_rows[copied] = rows[source[copied]]
    new_rows[~copied] = added[-1 - source[~copied]]
    new_rows["end"] = new_ends
    out.rows = bytearray(new_rows.tobytes())
    out.qudits = bytearray(new_qudits.tobytes())
    out.targets = bytearray(new_targets.tobytes())
    out.params = list(frozen.params)
    out.terms = frozen.terms
    out.term_ends = frozen.term_ends

    def stripped():
        operations = _circuit_of(n, d, gate_data, _copy_store(frozen)).operations
        tick = CircuitInstruction(gate_data, "TICK")
        return _circuit_of(n, d, gate_data,
                           [tick if instr.gate_id == FEEDBACK_GATE_ID else instr for instr in operations])

    rewritten = Rewritten(_circuit_of(n + spares, d, gate_data, out), stripped, n, kept, ir_rows)
    rewritten.frozen = _circuit_of(n, d, gate_data, frozen)
    return rewritten


def rewrite(circuit: Circuit) -> Rewritten:
    """
    Time and memory are linear in the circuit.

    Raises:
        ValueError: If a FEEDBACK names no earlier M or M_X record or another Pauli, the circuit
            has a FEEDBACK and a composite dimension, or it has a gate that Program refuses as not
            Clifford.
        IndexError: If a gate acts on a qudit outside the circuit.
    """
    circuit = one_added_up(circuit)
    # Sizes set by hand since the circuit was made, in the words of Circuit.
    for name in ("num_qudits", "dimension"):
        value = getattr(circuit, name)
        if not hasattr(value, "__index__"):
            raise TypeError(f"{name} must be an integer, not {value!r}")
    store = _store_of(circuit)
    if store is not None:
        made = _rewrite_store(circuit, store)
        if made is not None:
            return made
    n, d = circuit.num_qudits, circuit.dimension
    operations, used, measured, feedback, records, identities, from_end = _parse(circuit)
    # add_gate checks this, but the dimension may have been set since.
    if feedback and not isprime(d):
        raise ValueError(f"FEEDBACK needs a prime dimension, not {d}.")
    next_use = _next_uses(used, measured, feedback)
    resets = _find_resets(used, measured, records, feedback, next_use, d)
    in_reset = {i for run in resets.values() for i in run}
    gate_data = circuit.gate_data

    last_reader = {}
    for i, (record, *_) in feedback.items():
        if i not in in_reset:
            last_reader[record] = i     # FEEDBACK comes in the order of its positions
    # A record can control from its own qudit while nothing else touches that qudit.
    in_place = {record for record, end in last_reader.items()
                if records[measured[record]] == _M and next_use[record] > end}

    # The circuit as it is emitted: positions below 0 aside, operations are copied in whole runs.
    source = operations
    if from_end:
        source = operations.copy()
        for i in from_end:
            instr, qudits = operations[i], used[i]
            # A copy, which keeps the gate_id and names as they are now.
            source[i] = copy.copy(instr)
            source[i].qudit_index = qudits[0]
            if len(qudits) == 2:
                source[i].target_index = qudits[1]

    out, ir_rows, kept = [], [], []
    record_of = {at: record for record, at in enumerate(measured)}
    control = {}                        # record -> the qudit that holds it
    free, taken, spares = [], set(), 0  # free is a heap
    release = {}                        # position of a FEEDBACK -> spares that are free after it
    start, row = 0, 0                   # the first position not yet emitted, and its IR row

    made = {}                           # one instruction per gate and qudits

    def emit(name, qudit, target=None):
        instr = made.get((name, qudit, target))
        if instr is None:
            instr = made[name, qudit, target] = CircuitInstruction(gate_data, name, qudit, target)
        out.append(instr)
        ir_rows.append(row)

    for i in sorted([*feedback, *records, *identities]):
        out.extend(source[start:i])
        ir_rows.extend(range(row, row + i - start))
        row += i - start
        start = i + 1
        if i in feedback:
            record, qudit, x, z = feedback[i]
            if i in resets:
                emit("RESET", qudit)
                kept.append(False)
            elif i not in in_reset:
                for unit, gates in ((x, ("CNOT", "CNOT_INV")), (z, ("CZ", "CZ_INV"))):
                    if unit:
                        emit(gates[unit < 0], control[record], qudit)
            for spare in release.pop(i, ()):
                heapq.heappush(free, spare)
        elif i in records:
            gate = records[i]
            out.append(source[i])
            ir_rows.append(row)
            kept.append(True)
            record = record_of.get(i)
            if record in last_reader:
                qudit = used[i][0]
                if record in in_place:
                    control[record] = qudit
                else:
                    if free:
                        spare = heapq.heappop(free)
                    else:
                        spare, spares = n + spares, spares + 1
                    if spare in taken:
                        emit("RESET", spare)
                        kept.append(False)
                    taken.add(spare)
                    control[record] = spare
                    if gate == _M_X:
                        emit("H_INV", qudit)
                    emit("CNOT", qudit, spare)
                    if gate == _M_X:
                        emit("H", qudit)
                    release.setdefault(last_reader[record], []).append(spare)
        else:
            continue                    # the identity has no IR row
        row += 1
    out.extend(source[start:])
    ir_rows.extend(range(row, row + len(source) - start))

    source_operations = operations.copy()

    def stripped():
        tick = CircuitInstruction(gate_data, "TICK")
        return _circuit_of(n, d, gate_data,
                           [tick if i in feedback else instr for i, instr in enumerate(source_operations)])

    return Rewritten(_circuit_of(n + spares, d, gate_data, out), stripped, n, kept, ir_rows)


# The state of `random` for the one reference shot of the frame sampler.
_REFERENCE_STATE = random.Random(0).getstate()
# What a Program draws from that state for the shot that a sampler of noise events leaves, and the state of its shot.
_EVENTS_SEED = random.Random(0).getrandbits(64)
_EVENTS_STATE = random.Random(_EVENTS_SEED).getstate()


class _OneReference(Program):
    """
    The Program of a rewritten circuit.  Its frame sampler makes the reference shot once, from a
    fixed state of `random`, and keeps what it built: the frame simulator randomizes the outcomes
    around any one shot.  Later calls draw nothing from `random`, and do not check the rewritten
    circuit for changes: FeedbackProgram makes a new one where the original changes.

    The samplers of noise events may draw its shots (`_own_frames`). They need no reference shot, and the
    seed of the one that they leave is fixed here, so they too draw nothing from `random`.
    """

    _own_frames = False
    kept = None                         # whether the frame cache is kept, None before it is built
    events = False                      # whether an event sampler answered the call that checks the circuit

    @staticmethod
    def _reference_seed() -> int:
        return _EVENTS_SEED

    def keep(self) -> bool:
        if self.kept is None:
            state, noise_state = random.getstate(), np.random.get_state()
            random.setstate(_REFERENCE_STATE)
            try:
                # Program keeps the cache of a call on the circuit of the call before it: say this
                # one is, so that one reference shot is enough.
                self._frame_signature = (tuple(map(id, self.circuits)),
                                         tuple(len(_backend.compile_operations(c)) for c in self.circuits))
                Program.sample_measurements(self, 0)
            finally:
                random.setstate(state)
                np.random.set_state(noise_state)
            cache = self._frame_cache
            # Every call without a cache was one of an event sampler. A dense circuit keeps no plan in the program.
            self.kept, self.events = True, cache is None
            if cache is not None:
                cache.matches = lambda program: True
        return self.kept

    def _frame_shots(self, shots: int) -> tuple:
        if not self.events:
            return super()._frame_shots(shots)
        # The frame simulator after a call with events, with the reference shot that keep() gives it.
        state = random.getstate()
        random.setstate(_REFERENCE_STATE)
        try:
            return super()._frame_shots(shots)
        finally:
            random.setstate(state)

    def _cached_frame_shots(self, cache, shots: int, detectors: bool) -> tuple:
        if not self.kept:
            return super()._cached_frame_shots(cache, shots, detectors)
        plan = copy.copy(cache.plan)
        plan.shots = int(shots)
        stream = _FrameStream(plan, cache.noise_model, cache.stream_noise)
        if cache.stream_noise is None:
            cache.stream_noise = stream.noise
        return _FrameShots(stream, cache.reference), cache.detector_info


class FeedbackProgram:
    """
    The sampling methods of Program for a circuit with FEEDBACK.  Arguments, results and messages
    are Program's.  A call after a change of the circuit rewrites it again.  The frame sampler
    keeps one reference shot, so under the same NumPy seed it gives the same rows whatever the
    state of `random`.  measurement_results and stabilizer_tableau hold the reference shot of the
    last call, and only the original's qudits and records.
    """

    def __init__(self, circuit: Circuit):
        self.circuits = [circuit]
        # The reference shot of the last call that made one: the state of `random` for it, the
        # circuit it replays, and the shot once it is read.
        self._state = self._replayed = self._shot = None
        self._build()

    def _build(self):
        """Rewrites the circuit, and notes what it was."""
        circuit = self.circuits[0]
        # Program's test for a changed circuit (see _FrameCache), and nothing else of its cache. A signal handler can change
        # the circuit while it is rewritten, so this comes first.
        entries, fields, params, copies, plain, _ = _FrameCache.snapshot_and_kind(self.circuits)
        rewritten = rewrite(circuit)
        self._seen = _FrameCache(entries, fields, params, copies, None, None, None, None, None, None, 0, None, None,
                                 plain)
        # The circuit for the replay of the reference shot, which may come after a change.
        self._frozen = rewritten.frozen
        if self._frozen is None:
            self._frozen = _circuit_of(circuit.num_qudits, circuit.dimension, circuit.gate_data,
                                       [_frozen(instr) for instr in circuit.operations])
        self.num_qudits, self.dimension = circuit.num_qudits, circuit.dimension
        self._rewritten = rewritten
        self._program = _OneReference(rewritten.circuit)
        try:
            # The reference shot, which checks the circuit on the way.
            self._program.keep()
        except (ValueError, IndexError):
            # Raise what Program says about the circuit as it was written.
            Program(rewritten.stripped)
            Program._build_ir([rewritten.stripped], 1, sample_noise=False)
            raise

    def _refresh(self):
        if not self._seen.same_circuits(self.circuits):
            self._build()

    def _before_call(self, options: dict):
        if options.get("method") == "dem":
            return                      # no reference shot: the last one stays, as with Program
        kept = (options.get("method", "frame") == "frame" and options.get("reference", "tableau") == "tableau"
                and self._program.keep())
        state = random.getstate() if not kept else _EVENTS_STATE if self._program.events else _REFERENCE_STATE
        if state != self._state or self._replayed is not self._frozen or not kept:
            self._state, self._replayed, self._shot = state, self._frozen, None

    def _columns(self, records: np.ndarray, bit_packed: bool, reset_columns: bool = True) -> np.ndarray:
        kept = self._rewritten.kept
        records = records[:, kept if reset_columns else kept[_measured_rows([self._rewritten.circuit])]]
        return np.packbits(records.astype(np.uint8), axis=1, bitorder="little") if bit_packed else records

    def sample_measurements(self, shots: int, *, bit_packed: bool = False, **options) -> np.ndarray:
        self._refresh()
        if bit_packed and self.dimension != 2:
            return Program(self._rewritten.stripped).sample_measurements(shots, bit_packed=True, **options)
        self._before_call(options)
        return self._columns(self._program.sample_measurements(shots, **options), bit_packed,
                             options.get("_reset_columns", True))

    def iter_measurements(self, shots: int, *, bit_packed: bool = False, **options):
        self._refresh()
        if bit_packed and self.dimension != 2:
            return Program(self._rewritten.stripped).iter_measurements(shots, bit_packed=True, **options)
        self._before_call(options)
        chunks = self._program.iter_measurements(shots, **options)
        return (self._columns(chunk, bit_packed, options.get("_reset_columns", True)) for chunk in chunks)

    def sample_detectors(self, shots: int, **options) -> tuple:
        self._refresh()
        self._before_call(options)
        return self._program.sample_detectors(shots, **options)

    def iter_detectors(self, shots: int, **options):
        self._refresh()
        self._before_call(options)
        return self._program.iter_detectors(shots, **options)

    def _reference(self):
        """A Program on which the noiseless shot of the last call ran, feedback and all."""
        if self._state is None:
            return None
        if self._shot is None:
            now = random.getstate()
            random.setstate(self._state)
            try:
                self._shot = _run_on_tableau(self._replayed)
            finally:
                random.setstate(now)
        return self._shot

    @property
    def measurement_results(self) -> list:
        shot = self._reference()
        return [[] for _ in range(self.num_qudits)] if shot is None else shot[1]

    @property
    def stabilizer_tableau(self):
        shot = self._reference()
        return Program(self._rewritten.stripped).stabilizer_tableau if shot is None else shot[0]


def _frozen(instr):
    """The instruction, with params of its own."""
    if not instr.params:
        return instr
    frozen = copy.copy(instr)
    frozen.params = dict(instr.params)
    return frozen


def _run_on_tableau(circuit: Circuit) -> tuple:
    """
    One noiseless shot of a circuit with FEEDBACK on the tableau: (the tableau, the results by qudit
    and round).  A RESET runs as M and then X^-m here, so that the shot does not depend on what
    Program.apply_gate does with RESET.
    """
    n, d, gate_data = circuit.num_qudits, circuit.dimension, circuit.gate_data
    operations, _, _, feedback, *_ = _parse(circuit)
    program = Program(Circuit(n, d))
    results = [[] for _ in range(n)]
    values = []                         # the M and M_X records

    for i, instr in enumerate(operations):
        gate = instr.gate_id
        if i in feedback:
            record, qudit, x, z = feedback[i]
            value = values[record]
            _apply_pauli_powers(program.stabilizer_tableau, qudit, x * value, z * value)
        elif gate == _RESET:
            result = program.apply_gate(CircuitInstruction(gate_data, "M", instr.qudit_index))
            results[result.qudit_index].append([result])
            _apply_pauli_powers(program.stabilizer_tableau, result.qudit_index, -result.measurement_value, 0)
        elif 1 <= gate <= 15 or gate == 22:
            result = program.apply_gate(instr)
            if gate in (_M, _M_X):
                results[result.qudit_index].append([result])
                values.append(result.measurement_value)
    return program.stabilizer_tableau, results


def detector_error_model(circuit: Circuit, **options):
    """DetectorErrorModel.from_circuit for a circuit with FEEDBACK, with the original's source names."""
    from .dem import DetectorErrorModel

    rewritten = rewrite(circuit)
    Program._build_ir([rewritten.stripped], 1, sample_noise=False)

    def original(text: str) -> str:
        return re.sub(r"@(\d+)", lambda match: f"@{rewritten.ir_rows[int(match[1])]}", text)

    try:
        model = DetectorErrorModel.from_circuit(rewritten.circuit, **options)
    except (ValueError, IndexError) as error:
        raise type(error)(original(str(error))) from None
    for mechanism in model.mechanisms:
        mechanism.source = original(mechanism.source)
    return model
