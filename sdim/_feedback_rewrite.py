"""
Paulis controlled by measurement records (FEEDBACK, written CNOT rec[-1] q) for the frame sampler,
the detectors and the error model, which refuse the gate.  Internal.

`rewrite` turns a circuit with FEEDBACK into one without it.  After M the measured qudit is in the
state of its record, so a gate controlled by that qudit does what the gate controlled by the record
does.  The record is copied to a spare qudit with a SUM when the measured qudit is touched before
its last reader, and after M_X always.  A feedback that sends the qudit just measured back to |0>
becomes a RESET.  `FeedbackProgram` and `detector_error_model` run the rewritten circuit and hide
the spare qudits and the records of the added RESETs.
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
from .circuit import Circuit, CircuitInstruction
from .gatedata import (FEEDBACK_PAULI_NAMES, FEEDBACK_PAULIS, NON_CLIFFORD_GATE_IDS,
                       MAGIC_ONLY_CLIFFORD_GATE_IDS, _non_clifford_gate_error)
from .program import Program, _FrameCache, _FrameShots, _FrameStream, _PROGRAM_REFUSAL

_UNITS = {FEEDBACK_PAULI_NAMES[gate]: units for gate, units in FEEDBACK_PAULIS.items()}
_M, _M_X, _RESET = 14, 15, 16
_REFUSED = frozenset(NON_CLIFFORD_GATE_IDS + MAGIC_ONLY_CLIFFORD_GATE_IDS) - {FEEDBACK_GATE_ID}
_TWO_QUDIT = (9, 10, 11, 12, 13, 18)


class Rewritten:
    """
    A circuit without FEEDBACK and how it relates to the circuit it came from.

    Attributes:
        circuit (Circuit): The rewritten circuit.  Its first num_qudits qudits are the original's.
        stripped (Circuit): The original with a TICK in the place of each FEEDBACK.
        num_qudits (int): The original's number of qudits.
        kept (np.ndarray): For each record of the rewritten circuit, counting RESET, whether the
            original has it.
        ir_rows (list): For each IR row of the rewritten circuit, the original's row it came from.
    """

    def __init__(self, circuit, stripped, num_qudits, kept, ir_rows):
        self.circuit = circuit
        self.stripped = stripped
        self.num_qudits = num_qudits
        self.kept = np.asarray(kept, dtype=bool)
        self.ir_rows = ir_rows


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


def rewrite(circuit: Circuit) -> Rewritten:
    """
    Time and memory are linear in the circuit.

    Raises:
        ValueError: If a FEEDBACK names no earlier M or M_X record or another Pauli, the circuit
            has a FEEDBACK and a composite dimension, or it has a gate that Program refuses as not
            Clifford.
        IndexError: If a gate acts on a qudit outside the circuit.
    """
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
            source[i] = CircuitInstruction(gate_data, instr.name, qudits[0],
                                           qudits[1] if len(qudits) == 2 else instr.target_index,
                                           params=instr.params)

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

    rewritten = Circuit(n + spares, d)
    rewritten.gate_data = gate_data
    rewritten.operations = out
    tick = CircuitInstruction(gate_data, "TICK")
    stripped = Circuit(n, d)
    stripped.gate_data = gate_data
    stripped.operations = operations.copy()
    for i in feedback:
        stripped.operations[i] = tick
    return Rewritten(rewritten, stripped, n, kept, ir_rows)


# The state of `random` for the one reference shot of the frame sampler.
_REFERENCE_STATE = random.Random(0).getstate()


class _OneReference(Program):
    """
    The Program of a rewritten circuit.  Its frame sampler makes the reference shot once, from a
    fixed state of `random`, and keeps what it built: the frame simulator randomizes the outcomes
    around any one shot.  Later calls draw nothing from `random`, and do not check the rewritten
    circuit for changes: FeedbackProgram makes a new one where the original changes.
    """

    kept = None                         # whether the frame cache is kept, None before it is built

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
            self.kept = cache is not None
            if self.kept:
                cache.matches = lambda program: True
        return self.kept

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
        self._build()

    def _build(self):
        """Rewrites the circuit, and notes what it was."""
        circuit = self.circuits[0]
        rewritten = rewrite(circuit)
        # The checks of the circuit as it was written, with their messages.
        Program(rewritten.stripped)
        Program._build_ir([rewritten.stripped], 1, sample_noise=False)
        # Program's test for a changed circuit (see _FrameCache), and nothing else of its cache.
        entries, fields, params, copies, plain, _ = _FrameCache.snapshot_and_kind(self.circuits)
        self._seen = _FrameCache(entries, fields, params, copies, None, None, None, None, None, None, 0, None, None,
                                 plain)
        # The circuit for the replay of the reference shot, which may come after a change.
        frozen = Circuit(circuit.num_qudits, circuit.dimension)
        frozen.gate_data = circuit.gate_data
        frozen.operations = [_frozen(instr) for instr in circuit.operations]
        self._frozen = frozen
        self.num_qudits, self.dimension = circuit.num_qudits, circuit.dimension
        self._rewritten = rewritten
        self._program = _OneReference(rewritten.circuit)
        self._state = None
        self._shot = None

    def _refresh(self):
        if not self._seen.same_circuits(self.circuits):
            self._build()

    def _before_call(self, options: dict):
        kept = (options.get("method", "frame") == "frame" and options.get("reference", "tableau") == "tableau"
                and self._program.keep())
        state = _REFERENCE_STATE if kept else random.getstate()
        if state != self._state or not kept:
            self._state, self._shot = state, None

    def _columns(self, records: np.ndarray, bit_packed: bool) -> np.ndarray:
        records = records[:, self._rewritten.kept]
        return np.packbits(records.astype(np.uint8), axis=1, bitorder="little") if bit_packed else records

    def sample_measurements(self, shots: int, *, bit_packed: bool = False, **options) -> np.ndarray:
        self._refresh()
        if bit_packed and self.dimension != 2:
            return Program(self._rewritten.stripped).sample_measurements(shots, bit_packed=True, **options)
        self._before_call(options)
        return self._columns(self._program.sample_measurements(shots, **options), bit_packed)

    def iter_measurements(self, shots: int, *, bit_packed: bool = False, **options):
        self._refresh()
        if bit_packed and self.dimension != 2:
            return Program(self._rewritten.stripped).iter_measurements(shots, bit_packed=True, **options)
        self._before_call(options)
        chunks = self._program.iter_measurements(shots, **options)
        return (self._columns(chunk, bit_packed) for chunk in chunks)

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
                self._shot = _run_on_tableau(self._frozen)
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
    and round).  At any prime q a power of a Pauli is the Pauli between two MUL gates.
    """
    n, d, gate_data = circuit.num_qudits, circuit.dimension, circuit.gate_data
    operations, _, _, feedback, *_ = _parse(circuit)
    program = Program(Circuit(n, d))
    results = [[] for _ in range(n)]
    values = []                         # the M and M_X records

    def apply(name, qudit, **params):
        return program.apply_gate(CircuitInstruction(gate_data, name, qudit, params=params or None))

    def apply_power(name, qudit, power):
        """name^power for X or Z, with 0 < power < d."""
        if d == 2:
            apply(name, qudit)
            return
        # MUL(c) X MUL(c)^-1 = X^c, and MUL(c) Z MUL(c)^-1 = Z^(1/c).
        c = power if name == "X" else pow(power, -1, d)
        apply("MUL", qudit, a=pow(c, -1, d))
        apply(name, qudit)
        apply("MUL", qudit, a=c)

    for i, instr in enumerate(operations):
        if i in feedback:
            record, qudit, x, z = feedback[i]
            value = values[record]
            for unit, name in ((x, "X"), (z, "Z")):
                if unit * value % d:
                    apply_power(name, qudit, unit * value % d)
        elif 1 <= instr.gate_id <= 16 or instr.gate_id == 22:
            result = program.apply_gate(instr)
            if instr.gate_id in (_M, _M_X, _RESET):
                results[result.qudit_index].append([result])
                if instr.gate_id != _RESET:
                    values.append(result.measurement_value)
                elif result.measurement_value:     # apply_gate only measures for RESET
                    apply_power("X", result.qudit_index, d - result.measurement_value)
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
