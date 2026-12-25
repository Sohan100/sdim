"""
sdim.program.Program's shots on the phase space engine (sdim/_phase_space.py): the raw records of
`sample_measurements(method="phase_space")`, and the frame samplers' reference shot with
`reference="phase_space"`.  The raw records also take circuits with Paulis controlled by records
(sdim._phase_feedback), which the frame samplers refuse.

A shot leaves its records and its last point.  `measurement_results` also holds which measurements
were deterministic, and `stabilizer_tableau` holds generators, and neither depends on the outcomes or
the noise.  So they wait until one of them is read (see Program._pending_reference): then one
noiseless tableau shot gives the flags and the X and Z blocks, and the point gives the phases.
"""

from __future__ import annotations

import copy
import operator
import random

import numpy as np

from . import _backend, _phase_feedback, _phase_space
from .program import (Program, _check_bit_packed, _check_simulation, _compact_tableau, _FrameCache, _FramePlan,
                      _FrameShots, _FrameStream, _prepare_frame, _same_tableau, _sample_dtype, _tableau_arrays)
from .tableau import tableau_prime
from .tableau.tableau_composite import WeylTableau
from .tableau.tableau_prime import ExtendedTableau, PendingIdentity
from ._signals import raised_by_signal_handler


class PointCache(_FrameCache):
    """
    What the phase space shots of one Program keep between calls: the IR, the detectors and the
    compiled plans, with the snapshot of the circuits and initial tableau they came from.  A later
    call uses them while `matches` holds (see _FrameCache).
    """

    def __init__(self, program):
        """
        Raises:
            ValueError: If the dimension is even or 2**31 or more, the initial tableau is not of the
                program's size, it is neither |0...0> nor an ExtendedTableau whose destabilizers
                pair with its stabilizers, or Program._build_ir refuses the circuits.
        """
        before = _FrameCache.snapshot_before(program.circuits, True)
        # This one stays where a signal handler changes the circuits, since the shot below is replayed on it.
        snapshot = _FrameCache.snapshot_after(before, program.circuits, True)
        circuits, feedback = _checked(program.circuits, program._tableau_size()[0])
        size = n, q = program._tableau_size()
        if q % 2 == 0 or q >= 2 ** 31:
            raise ValueError(f"The phase space method needs an odd dimension below 2**31, not {q}.  At even "
                             "dimensions no such method is exact (see sdim/tableau/PHASE_SPACE.md).")
        initial = program._shot_initial()
        pending = type(initial) is PendingIdentity and tableau_prime.plain_copies()
        if not pending:
            initial = program.initial_tableau
            if type(initial) not in (ExtendedTableau, WeylTableau):
                raise ValueError("The phase space method needs an ExtendedTableau or a WeylTableau as the initial "
                                 f"tableau, not {type(initial).__name__}.")
        if (initial.num_qudits, initial.dimension) != size:
            raise ValueError(f"The initial tableau has size {(initial.num_qudits, initial.dimension)} and the "
                             f"program {size}.")
        # Copied before it is read, as the circuits are above.
        try:
            kept = None if pending else _tableau_copy(initial)
            self.kept = snapshot is not None
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            self.kept = False
        if not self.kept:
            # Params or a tableau that can't be copied: the cache serves this call only, and the call
            # settles its shot at once, on the circuits and the tableau themselves.  An exception can stop
            # that shot, and then `frozen_circuits` sees whether they have changed since.
            arrays = None if pending else _tableau_arrays(initial)
            if arrays is not None:
                arrays = arrays[:3] + (tuple(x.copy() if type(x) is np.ndarray else x for x in arrays[3]),)
            kept = initial, arrays
        # From |0...0> no start step is needed: its generators are Z's of phase 0, in any basis.
        self.start = None
        # P is the one of the tableau's class, so the plans are too.
        self.weyl = type(initial) is WeylTableau
        if not pending and ((initial.x_block % q).any() or (initial.phase_vector % q).any()):
            if type(initial) is WeylTableau:
                raise ValueError("The phase space method starts a WeylTableau, the tableau of composite dimensions, "
                                 "from |0...0> only (see sdim/tableau/PHASE_SPACE.md, section 6).")
            self.start = _phase_space.tableau_points(initial)
        ir_array, detector_info, noise_model = _rows_of(circuits, feedback, n)
        self.feedback = bool(feedback)
        *snapshot, plain, store_params = (_FrameCache.snapshot_after(before, program.circuits, True) or snapshot
                                          if self.kept else ([], [], [], [], None, ()))
        super().__init__(*snapshot, kept, size, ir_array, detector_info, noise_model, None, None, None, None, plain)
        self.store_params = store_params
        self.pending_size = size if pending else None
        self.live = None if self.kept else program.circuits
        gid = ir_array["gate_id"]
        self.record_qudit = np.asarray(ir_array["qudit_index"][(gid >= 14) & (gid <= 16)], dtype=np.int64)
        self.points = [None, None]

    def same_circuits(self, circuits) -> bool:
        return self.kept and super().same_circuits(circuits)

    def frozen_circuits(self) -> list:
        """
        Raises:
            RuntimeError: If the call couldn't copy the circuits and the tableau, an exception stopped
                its shot, and one of them has changed since.
        """
        if self.kept:
            return super().frozen_circuits()
        try:
            rows = _rows_of(*_checked(self.live, self.size[0]), self.size[0])[0]
            same = np.array_equal(rows, self.ir_array)
        except Exception as caught:     # a gate that no shot takes, or a list without its circuits
            if raised_by_signal_handler(caught):
                raise
            same = False
        initial, arrays = self.initial
        if not same or (arrays is not None and not _same_tableau(_tableau_arrays(initial), arrays)):
            raise RuntimeError("An exception stopped the shot of the last call before its measurement results and tableau "
                               "were there, and the circuits or the initial tableau have changed since.  Sample again to "
                               "get new ones.")
        return self.live

    def point_plan(self, noisy: bool) -> _phase_space.PointPlan:
        """The compiled circuit, with or without its noise gates."""
        plan = self.points[noisy]
        if plan is None:
            ir = self.ir_array
            noise = (ir["gate_id"] == 17) | (ir["gate_id"] == 18)
            if not noisy and noise.any():
                ir = ir[~noise]
            plan = _phase_space.compile_ir(ir, *self.size, self.noise_model, self.start, self.weyl)
            self.points[noisy] = plan
            if not noise.any():
                self.points = [plan, plan]
        return plan

    def frame_plan(self, shots: int) -> _FramePlan:
        if self.plan is None:
            # No qudit has more rounds than the circuit has gates.
            self.plan = _prepare_frame(self.ir_array, self.ir_array.shape[0] + 1, *self.size, shots)
        plan = object.__new__(_FramePlan)
        plan.__dict__.update(self.plan.__dict__)
        plan.shots = shots
        return plan


def _tableau_copy(tableau) -> tuple:
    """The `initial` of a _FrameCache: a copy, and its arrays compacted."""
    kept = copy.deepcopy(tableau)
    return kept, _compact_tableau(_tableau_arrays(kept))


class PendingShot:
    """
    A shot whose results and tableau wait to be read, in the place of a _PendingReference: its
    outcomes in circuit order and its last point.
    """

    def __init__(self, cache: PointCache, values: np.ndarray, point: np.ndarray):
        self.cache = cache
        self.values = values
        self.point = point
        self.results = self.tableau = True

    def settle(self, helper) -> None:
        """Turns the noiseless tableau shot that `helper` ran into this shot."""
        if self.results:
            results = helper._measurement_results
            rounds = [0] * len(results)
            for qudit, value in zip(self.cache.record_qudit.tolist(), self.values.tolist()):
                results[qudit][rounds[qudit]][0].measurement_value = value
                rounds[qudit] += 1
        if self.tableau:
            tableau = helper._stabilizer_tableau
            phases = _phase_space.weyl_phases if type(tableau) is WeylTableau else _phase_space.tableau_phases
            tableau.phase_vector[:] = phases(tableau.x_block, tableau.z_block, self.point, tableau.dimension)


def feedback_program(circuit, tableau=None) -> Program:
    """
    A Program of a circuit with FEEDBACK, whose constructor refuses the gate: only
    sample_measurements(method="phase_space") runs it, and every other call refuses it as before.
    """
    stripped = _phase_feedback.without_feedback([circuit], circuit.num_qudits)[0]
    program = Program(stripped[0], tableau)
    program.circuits = [circuit]
    return program


def _rows_of(circuits, feedback, num_qudits: int) -> tuple:
    """(IR, detectors, noise model) of the circuits and FEEDBACK gates that `_checked` returns."""
    ir_array, _, detector_info, noise_model = Program._build_ir(circuits, 1, sample_noise=False, num_qudits=num_qudits)
    if feedback:
        ir_array = _phase_feedback.add_rows(ir_array, feedback)
    return ir_array, detector_info, noise_model


def _checked(circuits, num_qudits: int) -> tuple:
    """
    simulate's checks of the circuits, which pass FEEDBACK here: (the circuits to build the IR of,
    their FEEDBACK gates) as _phase_feedback.without_feedback returns them.
    """
    try:
        _check_simulation(circuits)
        return circuits, []
    except ValueError:
        # Only a refused program is searched for FEEDBACK.
        if not _phase_feedback.has_feedback(circuits):
            raise
    stripped, rows = _phase_feedback.without_feedback(circuits, num_qudits)
    _check_simulation(stripped)
    return stripped, rows


def _cache(program) -> PointCache:
    """The program's cache, made again after a change, and then simulate's checks of the circuits too."""
    cache = program.__dict__.get("_point_cache")
    if cache is None or not cache.matches(program):
        program.__dict__["_point_cache"] = None
        cache = PointCache(program)
        if cache.kept:
            program.__dict__["_point_cache"] = cache
    return cache


def _leave(program, cache: PointCache, values: np.ndarray, point: np.ndarray) -> None:
    """Makes a shot the program's last one."""
    held = _phase_feedback.SettleView(cache) if cache.feedback else cache
    program._pending_reference = PendingShot(held, values, point)
    program._measurement_results = program._stabilizer_tableau = None
    if not cache.kept:
        program._settle_reference()


def sample_measurements(program, shots, chunk_size, dtype, bit_packed: bool, reset_columns: bool = True) -> np.ndarray:
    """Program.sample_measurements(method="phase_space")."""
    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"Cannot sample a negative number of shots, {shots}.")
    if chunk_size is not None and operator.index(chunk_size) < 1:
        raise ValueError(f"chunk_size must be at least 1, not {chunk_size}.")
    dimension = program._tableau_size()[1]
    dtype = _sample_dtype(dtype, dimension)
    if bit_packed:
        _check_bit_packed(dimension)
    cache = _cache(program)
    plan = cache.point_plan(True)
    shown = short = None
    if not reset_columns:
        gates = cache.ir_array["gate_id"]
        shown = np.flatnonzero(gates[(gates >= 14) & (gates <= 16)] != 16)
        short = copy.copy(plan)
        short.records = plan.records[shown]
    shape = shots, (short or plan).records.shape[0]
    if shots == 0:
        return np.empty(shape, dtype=dtype)
    # One draw from each generator, so that random.seed and np.random.seed both change the shots.
    seed = random.getrandbits(64) ^ int(np.random.randint(0, 2 ** 64, dtype=np.uint64))
    out = _backend.output_empty(shape, dtype)
    if short is None:
        _, point = plan.run(seed, shots, out=out)
        last = out[-1].astype(np.int64)
    else:
        # The program keeps every record of the last shot, so the last block runs with all of them.
        first = (shots - 1) // plan.block * plan.block
        if first:
            short.run(seed, shots, 0, first, out[:first])
        rows, point = plan.run(seed, shots, first)
        out[first:] = rows[:, shown]
        last = rows[-1].astype(np.int64)
    _leave(program, cache, last, point)
    return out


def frame_shots(program, shots: int) -> tuple:
    """
    Program._frame_shots with a reference shot from the engine: (its _FrameShots, the detector data,
    the cache).  The reference shot takes one 64-bit draw from `random`, and the frame's draws are
    those of the other reference shot.
    """
    cache = reference_cache(program)
    plan = cache.frame_plan(shots)
    values, point = cache.point_plan(False).run(random.getrandbits(64), 1)
    stream = _FrameStream(plan, cache.noise_model, cache.stream_noise)
    if cache.stream_noise is None:
        cache.stream_noise = stream.noise
    _leave(program, cache, values[0], point)
    return _FrameShots(stream, values[0]), cache.detector_info, cache


def reference_cache(program) -> PointCache:
    """The cache of a program for a reference shot from the engine, or the error for one that can have none."""
    if not program._starts_in_basis_state():
        raise ValueError('reference="phase_space" needs an initial tableau that is a computational basis state, '
                         'as the frame simulator does.  sample_measurements(method="phase_space") takes any.')
    cache = _cache(program)
    if cache.feedback:
        _check_simulation(program.circuits)     # raises: a frame shot has no rule for FEEDBACK
    return cache


def with_reference(program, make):
    """
    make(), a sampler of noise events, with a reference shot from the engine in the place of the one that it left. The
    shot takes the draw from `random` that the other one took. None if make() gives None, and then nothing was drawn.
    """
    cache = reference_cache(program)
    before = random.getstate()
    sampler = make()
    if sampler is not None:
        random.setstate(before)
        values, point = cache.point_plan(False).run(random.getrandbits(64), 1)
        _leave(program, cache, values[0], point)
    return sampler
