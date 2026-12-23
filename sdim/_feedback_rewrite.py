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

import random
import re

import numpy as np

from ._magic_feedback import FEEDBACK_GATE_ID, read
from .circuit import Circuit, CircuitInstruction
from .gatedata import FEEDBACK_PAULI_NAMES, FEEDBACK_PAULIS
from .program import Program

_UNITS = {FEEDBACK_PAULI_NAMES[gate]: units for gate, units in FEEDBACK_PAULIS.items()}
_M, _M_X, _RESET = 14, 15, 16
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


def _qudits(instr, n: int) -> tuple:
    """The qudits a gate or noise instruction acts on, counted from 0.  Empty for annotations."""
    if not (1 <= instr.gate_id <= 18 or instr.gate_id == 22):
        return ()
    used = (instr.qudit_index, instr.target_index) if instr.gate_id in _TWO_QUDIT else (instr.qudit_index,)
    for q in used:
        if not -n <= q < n:
            raise IndexError(f"a gate acts on qudit {q}, but the circuit has {n} qudits")
    return tuple(q % n for q in used)


def _parse(circuit: Circuit) -> tuple:
    """
    Returns:
        tuple: The operations; per record the position of its M or M_X; per FEEDBACK position
            (record, qudit, x, z) with units x and z in -1, 0 and 1.
    """
    n, d = circuit.num_qudits, circuit.dimension
    operations = list(circuit.operations)
    measured, feedback = [], {}
    for i, instr in enumerate(operations):
        if instr.gate_id == FEEDBACK_GATE_ID:
            # The checks and messages of sdim.magic.
            ops = read(instr, len(measured), n, d)
            feedback[i] = (ops[0][1], ops[0][2], *_UNITS[instr.params["pauli"]])
        elif instr.gate_id in (_M, _M_X):
            measured.append(i)
    return operations, measured, feedback


def _find_resets(operations, measured, feedback, n: int, d: int) -> dict:
    """
    The runs of FEEDBACK that return a qudit just measured with M to |0>: consecutive gates on it
    that read its record and add X^-m, with nothing on the qudit between M and the last of them.

    Returns:
        dict: {position of the last gate of a run: the positions of the run}.
    """
    resets = {}
    for record, at in enumerate(measured):
        if operations[at].gate_id != _M:
            continue
        qudit = operations[at].qudit_index % n
        i = at + 1
        while i < len(operations) and qudit not in _qudits(operations[i], n) and feedback.get(i, (0, -1))[1] != qudit:
            i += 1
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
    Raises:
        ValueError: If a FEEDBACK names no earlier M or M_X record or another Pauli, or the circuit
            has a gate that is not Clifford.
        IndexError: If a gate acts on a qudit outside the circuit.
    """
    n, d = circuit.num_qudits, circuit.dimension
    operations, measured, feedback = _parse(circuit)
    resets = _find_resets(operations, measured, feedback, n, d)
    in_reset = {i for run in resets.values() for i in run}

    last_reader = {}
    for i, (record, *_) in feedback.items():
        if i not in in_reset:
            last_reader[record] = max(i, last_reader.get(record, i))
    # A record can control from its own qudit while nothing else touches that qudit.
    in_place = set()
    for record, end in last_reader.items():
        at = measured[record]
        if operations[at].gate_id != _M:
            continue
        qudit = operations[at].qudit_index % n
        if not any(qudit in _qudits(operations[i], n) or (i in feedback and feedback[i][1] == qudit)
                   for i in range(at + 1, end + 1)):
            in_place.add(record)

    out, ir_rows, kept = [], [], []
    record_of = {at: record for record, at in enumerate(measured)}
    control = {}                        # record -> the qudit that holds it
    free, used, spares = [], set(), 0
    release = {}                        # position -> spares that are free after it
    row = 0                             # the original's IR row of the operation at hand

    def emit(name, qudit, target=None, params=None):
        out.append(CircuitInstruction(circuit.gate_data, name, qudit, target, params=params))
        ir_rows.append(row)

    for i, instr in enumerate(operations):
        if i in feedback:
            record, qudit, x, z = feedback[i]
            if i in resets:
                emit("RESET", qudit)
                kept.append(False)
            elif i not in in_reset:
                for unit, gates in ((x, ("CNOT", "CNOT_INV")), (z, ("CZ", "CZ_INV"))):
                    if unit:
                        emit(gates[unit < 0], control[record], qudit)
        elif instr.gate_id != 0:
            qudits = _qudits(instr, n)
            if qudits and (instr.qudit_index < 0 or (len(qudits) == 2 and instr.target_index < 0)):
                instr = CircuitInstruction(circuit.gate_data, instr.name, qudits[0],
                                           qudits[1] if len(qudits) == 2 else instr.target_index,
                                           params=instr.params)
            out.append(instr)
            ir_rows.append(row)
            if instr.gate_id in (_M, _M_X, _RESET):
                kept.append(True)
            record = record_of.get(i)
            if record in last_reader:
                qudit = qudits[0]
                if record in in_place:
                    control[record] = qudit
                else:
                    if free:
                        spare = min(free)
                        free.remove(spare)
                    else:
                        spare, spares = n + spares, spares + 1
                    if spare in used:
                        emit("RESET", spare)
                        kept.append(False)
                    used.add(spare)
                    control[record] = spare
                    if instr.gate_id == _M_X:
                        emit("H_INV", qudit)
                    emit("CNOT", qudit, spare)
                    if instr.gate_id == _M_X:
                        emit("H", qudit)
                    release.setdefault(last_reader[record], []).append(spare)
        free.extend(release.pop(i, ()))
        if instr.gate_id != 0:          # the identity has no IR row
            row += 1

    rewritten = Circuit(n + spares, d)
    rewritten.gate_data = circuit.gate_data
    rewritten.operations = out
    stripped = Circuit(n, d)
    stripped.gate_data = circuit.gate_data
    stripped.operations = [CircuitInstruction(circuit.gate_data, "TICK") if i in feedback else instr
                           for i, instr in enumerate(operations)]
    return Rewritten(rewritten, stripped, n, kept, ir_rows)


class FeedbackProgram:
    """
    The sampling methods of Program for a circuit with FEEDBACK.  Arguments, results and messages
    are Program's.  measurement_results and stabilizer_tableau hold the noiseless shot with the
    random draws of the last call, and only the original's qudits and records.
    """

    def __init__(self, circuit: Circuit):
        self.circuits = [circuit]
        self.num_qudits, self.dimension = circuit.num_qudits, circuit.dimension
        self._rewritten = rewrite(circuit)
        # The checks of the circuit as it was written, with their messages.
        Program(self._rewritten.stripped)
        Program._build_ir([self._rewritten.stripped], 1, sample_noise=False)
        self._program = Program(self._rewritten.circuit)
        self._state = None
        self._shot = None

    def _before_call(self):
        self._state, self._shot = random.getstate(), None

    def _columns(self, records: np.ndarray, bit_packed: bool) -> np.ndarray:
        records = records[:, self._rewritten.kept]
        return np.packbits(records.astype(np.uint8), axis=1, bitorder="little") if bit_packed else records

    def sample_measurements(self, shots: int, *, bit_packed: bool = False, **options) -> np.ndarray:
        if bit_packed and self.dimension != 2:
            return Program(self._rewritten.stripped).sample_measurements(shots, bit_packed=True, **options)
        self._before_call()
        return self._columns(self._program.sample_measurements(shots, **options), bit_packed)

    def iter_measurements(self, shots: int, *, bit_packed: bool = False, **options):
        if bit_packed and self.dimension != 2:
            return Program(self._rewritten.stripped).iter_measurements(shots, bit_packed=True, **options)
        self._before_call()
        chunks = self._program.iter_measurements(shots, **options)
        return (self._columns(chunk, bit_packed) for chunk in chunks)

    def sample_detectors(self, shots: int, **options) -> tuple:
        self._before_call()
        return self._program.sample_detectors(shots, **options)

    def iter_detectors(self, shots: int, **options):
        self._before_call()
        return self._program.iter_detectors(shots, **options)

    def _reference(self):
        """A Program on which the noiseless shot of the last call ran, feedback and all."""
        if self._state is None:
            return None
        if self._shot is None:
            now = random.getstate()
            random.setstate(self._state)
            try:
                self._shot = _run_on_tableau(self.circuits[0])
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


def _run_on_tableau(circuit: Circuit) -> tuple:
    """
    One noiseless shot of a circuit with FEEDBACK on the tableau: (the tableau, the results by qudit
    and round).  At any prime q a power of a Pauli is the Pauli between two MUL gates.
    """
    n, d, gate_data = circuit.num_qudits, circuit.dimension, circuit.gate_data
    operations, _, feedback = _parse(circuit)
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
