"""
Measurement records to detectors and observables, the counterpart of Stim's
`compile_m2d_converter` for qudits of dimension q.

A detector is what `Program.sample_detectors` gives: its expression evaluated mod q on the shifts
(m - r) mod q of a shot's records m from the records r of a noiseless reference sample.  With
skip_reference_sample=True, r is 0.  The reference sample takes 0 for every random measurement and
applies the Paulis that records control.  A detector that is fixed without noise gets the value Stim
gives it.  One that is random without noise can differ from Stim's at q = 2: from_stim writes an
inverted result such as `MPP !Z0` as Paulis around the measurement, so a random outcome of the
reference is 0 here, where Stim takes 0 and then inverts it.

Input rows hold one value per M and M_X, in circuit order (rec[0], rec[1], ...).  With
reset_columns=True they also hold a column per RESET, the layout of `Program.sample_measurements`.

A linear detector c + sum of a_j rec[j] is (c - sum a_j r_j) + sum a_j m_j, so the reference goes
into the constant and the kernel reads the records as they are.  sdim._native runs the kernel
(native/src/m2d.cpp); without it, _numpy_run gives the same bytes.
"""

from __future__ import annotations

import copy
import random

import numpy as np

from . import _backend
from .circuit import Circuit
from .gatedata import _MAGIC_ONLY_GATE_IDS, _is_prime_dimension, _magic_gate_name, _non_clifford_gate_error
from .program import (DetectorData, Program, _add_detector_entry, _bulk_ir_fields, _detector_batch, _detector_caches,
                      _detector_value, _DetectorProgram)
from ._sampling import _check_bit_packed, _sample_dtype
from .tableau._draws import private_draws
from .tableau.tableau_gates import _apply_pauli_powers

__all__ = ["M2DConverter", "compile_m2d_converter"]

_M, _M_X, _RESET, _DETECTOR, _OBSERVABLE, _FEEDBACK = 14, 15, 16, 19, 20, 33
# Gates that change no state in a noiseless run: N1, N2, DETECTOR, LOGICAL_OBSERVABLE, TICK and annotations.
_NO_EFFECT = frozenset((17, 18, 19, 20, 21, 34, 35))


class _Zero(random.Random):
    """A generator whose every choice is the first one: each random measurement reads 0."""

    def choice(self, sequence):
        return sequence[0]

    def randint(self, a, b):          # the draw of the tableau of a composite dimension
        return a


def compile_m2d_converter(circuit, *, skip_reference_sample: bool = False) -> "M2DConverter":
    """
    A converter from measurement records to detectors and observables.

    Args:
        circuit (Circuit | Program): The circuit, or a program for its circuits and initial state.
        skip_reference_sample (bool): Take every noiseless record to be 0 instead of simulating one.
            Right only for detectors whose noiseless value does not depend on that.  It also
            allows circuits that the tableau cannot run, such as those with T gates.

    Raises:
        ValueError: If a detector reads a record that is missing, or the reference sample needs a
            gate that is not Clifford.
    """
    return M2DConverter(circuit, skip_reference_sample=skip_reference_sample)


def _walk(circuits, q):
    """
    One pass over the instructions: (detector functions, detector entries, None, records, columns of a
    sample with the RESETs, detectors, observables, the column of each record, feedback, first
    non-Clifford gate id).  Raises the errors of bad detectors in circuit order.
    """
    templates, functions = _detector_caches()
    detector_data, detector_list = [], []
    records = columns = detectors = observables = 0
    record_columns = []        # the input column of each record with reset_columns
    feedback, magic = False, None
    for part in circuits:
        for instruction in part.operations:
            gate = instruction.gate_id
            if gate == _M or gate == _M_X:
                record_columns.append(columns)
                records += 1
                columns += 1
            elif gate == _RESET:
                columns += 1
            elif gate == _DETECTOR or gate == _OBSERVABLE:
                _add_detector_entry(instruction, records, detectors, observables, templates, functions,
                                    q, detector_data, detector_list)
                detectors += gate == _DETECTOR
                observables += gate == _OBSERVABLE
            elif gate == _FEEDBACK:
                feedback = True
            elif gate in _MAGIC_ONLY_GATE_IDS and magic is None:
                magic = gate
    return (detector_list, detector_data, None, records, columns, detectors, observables,
            np.array(record_columns, dtype=np.int64), feedback, magic)


def _walk_batched(circuits, q):
    """
    _walk by whole arrays, with the detectors in the groups Program._build_ir makes for the frame
    sampler, one per expression.  None where that does not take every detector; _walk then does, and
    raises what there is to raise.
    """
    templates, functions = _detector_caches()
    groups, logicals, record_columns = [], [], []
    records = columns = detectors = observables = 0
    feedback, magic = False, None
    for part in circuits:
        operations = part.operations
        fields = _bulk_ir_fields(operations, int(part.num_qudits))
        if fields is None:
            return None
        gates = fields[0]
        measured = (gates == _M) | (gates == _M_X)
        sampled = measured | (gates == _RESET)
        positions = np.flatnonzero((gates == _DETECTOR) | (gates == _OBSERVABLE))
        if positions.shape[0]:
            seen = np.cumsum(measured)[positions] + records
            batch = _detector_batch(operations, positions, gates, seen, templates, functions, q,
                                    detectors + observables, lazy=True)
            if batch is None:
                return None
            _, _, made, logical = batch
            groups += [(function, indices + detectors + observables, table) for function, indices, table in made]
            logicals.append(logical)
            count = int(np.count_nonzero(logical))
            observables += count
            detectors += logical.shape[0] - count
        record_columns.append(np.cumsum(sampled)[measured] - 1 + columns)
        records += int(np.count_nonzero(measured))
        columns += int(np.count_nonzero(sampled))
        feedback = feedback or bool((gates == _FEEDBACK).any())
        if magic is None:
            found = np.flatnonzero(np.isin(gates, list(set(_MAGIC_ONLY_GATE_IDS) - {_FEEDBACK})))
            magic = int(gates[found[0]]) if found.shape[0] else None
    logical = np.concatenate(logicals) if logicals else np.zeros(0, dtype=np.bool_)
    record_columns = np.concatenate(record_columns) if record_columns else np.zeros(0, dtype=np.int64)
    return ([], [], (groups, logical), records, columns, detectors, observables, record_columns, feedback, magic)


class M2DConverter:
    """
    Converts measurement records to detectors and observables (see compile_m2d_converter).

    Attributes:
        dimension (int): The qudit dimension q.
        num_measurements (int): Columns of an input row: one per M and M_X.
        num_resets (int): The number of RESETs, which adds columns with reset_columns=True.
        num_detectors, num_observables (int): Columns of the outputs.
        reference_sample (np.ndarray): The noiseless records used, int64, one per M and M_X.
    """

    def __init__(self, circuit, *, skip_reference_sample: bool = False):
        if isinstance(circuit, Program):
            circuits = list(circuit.circuits)
            initial = circuit.initial_tableau
        elif isinstance(circuit, Circuit):
            circuits, initial = [circuit], None
        else:
            raise TypeError(f"circuit must be a Circuit or a Program, not {type(circuit).__name__}.")
        q = int(circuits[0].dimension)
        if any(int(c.dimension) != q for c in circuits):
            raise ValueError("The circuits have different dimensions.")
        num_qudits = max(int(c.num_qudits) for c in circuits)
        if initial is not None:
            num_qudits = max(num_qudits, int(initial.num_qudits))
        self.dimension = q

        walked = _walk_batched(circuits, q) or _walk(circuits, q)
        detector_list, detector_data, groups, records, columns, detectors, observables, record_columns, \
            feedback, magic = walked
        self.num_measurements = records
        self.num_resets = columns - records
        self.num_detectors = detectors
        self.num_observables = observables
        self._record_columns = np.ascontiguousarray(record_columns, dtype=np.int64)

        if skip_reference_sample:
            reference = np.zeros(records, dtype=np.int64)
        else:
            if magic is not None:
                raise _non_clifford_gate_error(_magic_gate_name(magic),
                                               "The reference sample (try skip_reference_sample=True)")
            sample = _reference_sample(circuits, num_qudits, q, initial, feedback, columns)
            reference = sample[self._record_columns]
        self.reference_sample = reference
        self.reference_sample.flags.writeable = False

        info = DetectorData(detector_data=detector_data, detector_functions=detector_list,
                            num_detector_events=detectors, num_logical_operators=observables)
        if groups is not None:
            info._groups = groups
        program = _DetectorProgram(info, np.arange(records, dtype=np.int64), q)
        self._compile_targets(program, reference)
        # What one step of each sweep bit adds to each detector and observable, (sweep bits, detectors +
        # observables).  No gate of sdim reads sweep bits yet, so it has no rows.
        self._sweep_matrix = np.zeros((0, detectors + observables), dtype=np.int64)

    def _compile_targets(self, program, reference):
        """The linear targets as one CSR over records, the reference folded into the constants."""
        q = self.dimension
        lengths, rows, coefs, consts, cols = [], [], [], [], []
        self._other = []          # (output column, compiled function, records) of the other expressions
        for is_logical, base in ((False, 0), (True, self.num_detectors)):
            linear = program.linear[is_logical]
            if linear is not None:
                offsets, row, coef, const, col = linear
                lengths.append(np.diff(offsets))
                rows.append(row)
                coefs.append(coef)
                consts.append(const)
                cols.append(col + base)
            self._other += [(col + base, function, np.array(records, dtype=np.int64))
                            for col, function, records in program.other[is_logical]]

        def joined(parts):
            return np.ascontiguousarray(np.concatenate(parts), dtype=np.int64) if parts else np.zeros(0, np.int64)

        lengths, self._rows, self._coefs = joined(lengths), joined(rows), joined(coefs)
        self._offsets = np.zeros(lengths.shape[0] + 1, dtype=np.int64)
        np.cumsum(lengths, out=self._offsets[1:])
        self._cols = joined(cols)
        terms = np.zeros(self._rows.shape[0] + 1, dtype=np.int64)
        np.cumsum(self._coefs * reference[self._rows] % q, out=terms[1:])
        self._consts = (joined(consts) - (terms[self._offsets[1:]] - terms[self._offsets[:-1]])) % q

    def convert(self, measurements, *, dtype=np.int64, bit_packed: bool = False, input_bit_packed: bool = False,
                append_observables: bool = False, reset_columns: bool = False, sweep_bits=None):
        """
        The detectors and observables of each shot of `measurements`.

        Args:
            measurements: A (shots, num_measurements) array of any integer dtype or bool, holding
                residues mod q.  With reset_columns, (shots, num_measurements + num_resets).
            dtype ("auto" or an integer dtype, optional): dtype of the outputs, as in sample_detectors.
            bit_packed (bool): At q = 2, bit-packed outputs, as in sample_detectors.
            input_bit_packed (bool): At q = 2, `measurements` is uint8 with column c in bit c % 8 of
                byte c // 8 (Stim's layout).  The bits past the last column are not read.
            append_observables (bool): One array with the observables after the detectors.
            reset_columns (bool): The rows also hold a column per RESET, which no detector reads.
            sweep_bits (optional): A residue per shot and sweep bit, (shots, sweep bits), bit-packed
                with input_bit_packed.  The circuits of sdim have no sweep-controlled gate yet, so
                the only table that fits has no columns.

        Returns:
            tuple[np.ndarray, np.ndarray]: detectors and observables, or one array with
                append_observables.

        Raises:
            ValueError: If the array has the wrong shape or dtype, or holds a value outside [0, q).
        """
        q = self.dimension
        columns = self.num_measurements + (self.num_resets if reset_columns else 0)
        if bit_packed or input_bit_packed:
            _check_bit_packed(q)
        data = np.asarray(measurements)
        if data.dtype.kind not in "biu":
            raise ValueError(f"measurements must be an integer or bool array, not {data.dtype}.")
        width = (columns + 7) // 8 if input_bit_packed else columns
        if data.ndim != 2 or data.shape[1] != width:
            raise ValueError(f"measurements must have shape (shots, {width}), not {data.shape}.")
        if input_bit_packed and data.dtype != np.uint8:
            raise ValueError(f"Bit-packed measurements must be uint8, not {data.dtype}.")
        if data.dtype == bool:
            data = data.view(np.uint8)
        if not data.dtype.isnative:
            data = data.astype(data.dtype.newbyteorder("="))
        data = np.require(data, requirements=("C", "A"))
        shots = data.shape[0]
        sweep = None if sweep_bits is None else self._sweep_table(sweep_bits, shots, input_bit_packed)
        dtype = _sample_dtype(dtype, q)
        rows = self._record_columns[self._rows] if reset_columns else self._rows
        nd, no = self.num_detectors, self.num_observables
        widths = (nd + no, 0) if append_observables else (nd, no)
        packed_out = bit_packed and not self._other and sweep is None
        out_dtype = np.dtype(np.uint8) if packed_out else dtype
        outs = [(np.zeros if self._other else np.empty)((shots, (w + 7) // 8 if packed_out else w), dtype=out_dtype)
                for w in widths]
        native = _backend._native()
        run = _numpy_run if native is None else native.m2d_run
        bad = run(data, input_bit_packed, columns, q, self._offsets, rows, self._coefs, self._consts, self._cols,
                  outs[0], widths[0], outs[1], widths[1], packed_out)
        if bad is not None:
            shot, column = bad
            raise ValueError(f"measurements[{shot}, {column}] is {data[shot, column]}, "
                             f"which is not a residue mod {q}.")
        if self._other:
            self._fill_other(data, outs, widths, columns, input_bit_packed, reset_columns)
        if sweep is not None:
            self._add_sweep(sweep, outs, widths)
        if bit_packed and not packed_out:
            outs = [np.packbits(out.astype(np.uint8), axis=1, bitorder="little") for out in outs]
        return outs[0] if append_observables else (outs[0], outs[1])

    def _sweep_table(self, sweep_bits, shots, packed):
        """The sweep bits as (shots, sweep bits) residues, or None where they change nothing."""
        q, count = self.dimension, self._sweep_matrix.shape[0]
        table = np.asarray(sweep_bits)
        width = (count + 7) // 8 if packed else count
        if table.dtype.kind not in "biu" or table.shape != (shots, width) or (packed and table.dtype != np.uint8):
            raise ValueError(f"sweep_bits must have shape ({shots}, {width}), an integer or bool dtype (uint8 "
                             f"when bit-packed), and this circuit has {count} sweep bits.")
        if packed:
            table = np.unpackbits(table, axis=1, count=count, bitorder="little")
        if table.size and table.dtype != bool and (int(table.min()) < 0 or int(table.max()) >= q):
            raise ValueError(f"sweep_bits holds a value that is not a residue mod {q}.")
        if not count:
            return None
        if self._other:
            raise ValueError("Sweep bits need every detector and observable to be a linear expression.")
        return table.astype(np.int64)

    def _add_sweep(self, sweep, outs, widths):
        """Adds (sweep @ matrix) mod q to the outputs."""
        q, matrix = self.dimension, self._sweep_matrix % self.dimension
        first = 0
        for out, width in zip(outs, widths):
            part = matrix[:, first:first + width]
            first += width
            piece = max(1, (1 << 20) // max(width, 1))
            for start in range(0, sweep.shape[0], piece):
                total = out[start:start + piece].astype(np.int64)
                if sweep.shape[1] * (q - 1) ** 2 < 2 ** 62:
                    total = (total + sweep[start:start + piece] @ part) % q
                else:                              # one term at a time, each below 2**62
                    for j in range(sweep.shape[1]):
                        total = (total + sweep[start:start + piece, j, None] * part[j]) % q
                out[start:start + piece] = total

    def _fill_other(self, data, outs, widths, columns, input_bit_packed, reset_columns):
        """The expressions that are not linear, by their compiled functions, as the frame sampler runs them."""
        q = self.dimension
        shots = data.shape[0]
        piece = max(1, (1 << 20) // max(columns, 1))
        for start in range(0, shots, piece):
            values = data[start:start + piece]
            if input_bit_packed:
                values = np.unpackbits(values, axis=1, count=columns, bitorder="little")
            for column, function, records in self._other:
                at = self._record_columns[records] if reset_columns else records
                shifts = [(values[:, c].astype(np.int64) - r) % q
                          for c, r in zip(at.tolist(), self.reference_sample[records].tolist())]
                result = np.empty(values.shape[0], dtype=np.int64)
                result[...] = _detector_value(function, shifts)
                out = outs[0]
                if column >= widths[0]:
                    out, column = outs[1], column - widths[0]
                if result.size:
                    limits = np.iinfo(out.dtype)
                    if result.min() < limits.min or result.max() > limits.max:
                        raise ValueError(f"An expression has a value outside the range of dtype {out.dtype}.")
                out[start:start + piece, column] = result


def _numpy_run(data, packed_in, columns, q, offsets, rows, coefs, consts, cols, out0, width0, out1, width1,
               packed_out):
    """sdim._native.m2d_run in NumPy: the same bytes, and the same (shot, column) of a bad value."""
    shots = data.shape[0]
    piece = max(1, (1 << 21) // max(rows.shape[0] + columns + width0 + width1, 1))
    for start in range(0, shots, piece):
        values = data[start:start + piece]
        if packed_in:
            values = np.unpackbits(values, axis=1, count=columns, bitorder="little")
        bad = (values < 0) | (values >= q) if values.dtype.kind == "i" else values >= q
        if bad.any():
            shot, column = divmod(int(np.argmax(bad)), columns)
            return start + shot, column
        terms = values.T.astype(np.int64)[rows] * coefs[:, None] % q
        sums = np.zeros((rows.shape[0] + 1, values.shape[0]), dtype=np.int64)
        np.cumsum(terms, axis=0, out=sums[1:])
        result = (sums[offsets[1:]] - sums[offsets[:-1]] + consts[:, None]) % q
        whole = np.zeros((values.shape[0], width0 + width1), dtype=np.int64)
        whole[:, cols] = result.T
        for out, part in ((out0, whole[:, :width0]), (out1, whole[:, width0:])):
            if packed_out:
                out[start:start + piece] = np.packbits(part.astype(np.uint8), axis=1, bitorder="little")
            else:
                # Columns of the other expressions are filled after this.
                out[start:start + piece] = part
    return None


def _reference_sample(circuits, num_qudits, q, initial, feedback, columns) -> np.ndarray:
    """One noiseless sample, random outcomes 0: an int64 per M, M_X and RESET in circuit order."""
    program = Program(Circuit(num_qudits, q))
    if initial is not None:          # else the new program's tableau is the one of |0...0>
        program.initial_tableau = copy.deepcopy(initial)
        program.stabilizer_tableau = copy.deepcopy(program.initial_tableau)
    tableau = program.stabilizer_tableau
    sample = np.zeros(columns, dtype=np.int64)
    if not feedback and _is_prime_dimension(q) and _run_compiled(program, tableau, circuits, sample, initial is None):
        return sample
    operations = [instruction for part in circuits for instruction in part.operations]
    return _run_gates(program, tableau, operations, num_qudits, q, sample)


def _run_compiled(program, tableau, circuits, sample, reduced) -> bool:
    """_reference_sample by the compiled gate loop of the tableau (see TableauRunner); False where it cannot."""
    from .tableau import tableau_runner as runners
    runner = runners.TableauRunner.compile(circuits, tableau, program._qudit_positions, False, 1)
    if runner is None or not runner.accepts(tableau):
        return False
    native = _backend._native()
    if native is None or not runners._NATIVE_RUN:
        with private_draws(_Zero()):
            values = runner.run_records(tableau, program._shot_gate(), False)[1]
    else:
        if not reduced:                # a given initial tableau may hold entries of any size
            tableau.modulo()
        d, order, po = tableau._fast_params()
        ops, values, deterministic = runner.record_arrays()
        count = native.tableau_run(runner._program, runners._BIT_CODES, tableau.x_block, tableau.z_block,
                                   tableau.phase_vector, tableau.destab_x_block, tableau.destab_z_block,
                                   tableau.destab_phase_vector, d, order, po,
                                   runner.dimension == 2 and runners._BIT_ROWS, ops, values, deterministic,
                                   np.zeros(runner.num_qudits, dtype=np.int64), lambda _: 0, None)
        values = values[:count]
    sample[:] = values
    return True


def _run_gates(program, tableau, operations, num_qudits, q, sample) -> np.ndarray:
    """_reference_sample gate by gate, with the Paulis that records control."""
    records = []             # the M and M_X values so far
    column = 0
    program._tableau_noise_enabled = False
    with private_draws(_Zero()):
        for time, instruction in enumerate(operations):
            gate = instruction.gate_id
            if time % 32 == 0:
                tableau.modulo()
            if gate in _NO_EFFECT:
                continue
            if gate == _FEEDBACK:
                from ._magic_feedback import read, _FEEDBACK_X_OP
                for code, record, qudit, power in read(instruction, len(records), num_qudits, q):
                    step = power * records[record] % q
                    if step:
                        _apply_pauli_powers(tableau, qudit, step if code == _FEEDBACK_X_OP else 0,
                                            0 if code == _FEEDBACK_X_OP else step)
                continue
            result = program.apply_gate(instruction)
            if result is None:
                continue
            value = int(result.measurement_value) % q
            sample[column] = value
            column += 1
            if gate == _RESET:
                if value:
                    qudit = instruction.qudit_index
                    _apply_pauli_powers(tableau, qudit % num_qudits, q - value, 0)
            else:
                records.append(value)
    return sample
