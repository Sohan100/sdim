"""
Measurement records of circuits on a GPU, with the bytes of `RecordShots`. Internal: nothing in sdim calls it yet.

`record_plan` takes the relations of a `RecordPlan` of sdim._measurement_records at prime q. The kernels for circuits write the
detectors of the relations, and those of native/src/gpu/records.cpp the fills and the records. Relations that come again with
moved records, as those of the rounds of a memory, are kept once with their number.
"""

import ctypes
from typing import NamedTuple

import numpy as np

from . import _frame_forward as forward
from . import _gpu
from . import _gpu_folds as folds
from . import _measurement_records as records
from . import _poisson_plan as rules
from ._gpu_events import EventTiles, GpuStream
from ._gpu_frames import FramePlan, arrays_of, with_rounds
from ._primes import isprime
from ._tasks import _stream_key

_FILL_BLOCK = 1024
_ROW_RECORDS = 32
_MOVES = 1 << 31


class RecordArgs(ctypes.Structure):
    """RecordArgs of native/src/gpu/records.cpp. Every field has 8 bytes."""

    _fields_ = [(name, ctypes.c_uint64) for name in (
        "items parts many_parts ends own constants terms factors random fills found made column groups first_group start gamma "
        "stream q nprime value_bytes fill_words records rows stride").split()]


class Relations(NamedTuple):
    """
    The relations as records.cpp reads them. A row of `parts` is (first relation that is kept, last one + 1, times, the step of
    the records, the step of the relations, the number of the first relation in the circuit). `own` has the record of each relation that is kept, and a term with the bit _MOVES moves too.
    """

    parts: np.ndarray
    ends: np.ndarray
    own: np.ndarray
    constants: np.ndarray
    terms: np.ndarray
    factors: np.ndarray

    @property
    def nbytes(self) -> int:
        return sum(part.nbytes for part in self)


class GpuRecordPlan(NamedTuple):
    """The noise with a column for each relation, the relations, and the records that have a fill."""

    dimension: int
    records: int
    noise: FramePlan
    relations: Relations
    many_relations: int
    random: np.ndarray


def fold(ends, rows, coefs, constants, q: int) -> Relations:
    """The relations (ends, records, factors) of a `RecordPlan` with those that come again kept once."""
    ends, rows, coefs, constants = (np.asarray(part, np.int64) for part in (ends, rows, coefs, constants))
    own = rows[ends[1:] - 1]
    keep = np.ones(len(rows), bool)
    keep[ends[1:] - 1] = False
    terms, factors = rows[keep], (q - coefs[keep]) % q
    sizes = np.diff(ends) - 1
    first = np.cumsum(sizes) - sizes
    parts, moves = folds.fold(sizes, constants, terms, factors, own)
    table, at = [], 0
    for p in parts:
        table.append((at, at + p.last - p.first, p.times, p.step, p.last - p.first, p.first))
        at += p.last - p.first
    which = folds.kept(parts)
    here = folds.ranges(first[which], sizes[which])
    return Relations(np.array(table, np.int64).reshape(-1, 6), np.concatenate([[0], np.cumsum(sizes[which])]).astype(np.int64),
                     own[which].astype(np.uint32), constants[which].astype(np.uint32),
                     (terms[here] + moves[here] * _MOVES).astype(np.uint32),
                     ((factors[here].astype(np.uint64) << np.uint64(32)) % np.uint64(q)).astype(np.uint32))


def record_plan(circuits: list, n: int, q: int) -> GpuRecordPlan:
    """
    The arrays for the records of circuits that run one after the other on n qudits, all in the state 0 at the start.

    Raises:
        ValueError: For circuits that only the CPU can run: at composite q, with relations that are too long, with a gate that the
            forward sampler leaves to another one, or with too many places in the table of the noise.
    """
    if not isprime(q):
        raise ValueError("a GPU cannot draw the records of this circuit: its dimension is not a prime")
    plan = records.plan_of(circuits, n, q)
    if plan is None:
        raise ValueError("a GPU cannot draw the records of this circuit: it has no relations of a few records")
    *relations, constants = plan.relations
    noise = plan.noise
    if noise.native is not None:
        # The extension finds the relations faster, but only the numba twin has the noise as arrays.
        kinds = forward._Kinds(q)
        arrays = forward._read_operations(circuits, n, q, kinds, True, False)
        counts = np.bincount(arrays[2][4::5], minlength=len(kinds.kinds)).tolist()
        noise = forward.ForwardPlan(n, q, None, (*arrays[:3], *relations, len(constants)), kinds, counts)
    return GpuRecordPlan(q, plan.records, with_rounds(arrays_of(noise)), fold(*relations, constants, q), len(constants),
                         plan.random.astype(np.uint32))


class RecordTiles(EventTiles):
    """The records of a `GpuRecordPlan` in tiles of its noise."""

    _FIRST_EVENTS = "sdim_frame_events"
    _MODULE = "frames"

    def __init__(self, plan: GpuRecordPlan, key: tuple, gpu: _gpu.Device | None = None):
        self.records = plan
        super().__init__(plan.noise._replace(width=plan.records), key, rules.FRAME_STREAM, gpu)
        if self.empty:
            return
        q, shots, value = plan.dimension, self.plan.shots, self._dtype.itemsize
        blocks = -(-len(plan.random) // _FILL_BLOCK)
        self.pairs = max(self.pairs, shots // 64 * blocks)
        # The bytes of a column for a tile. A tile has a multiple of 64 shots.
        self._column = shots // 8 if q == 2 else shots * value
        self._column_bytes = self._column * (plan.many_relations + plan.records)
        names = ("sdim_record_bits", "sdim_record_bit_rows") if q == 2 else ("sdim_record_values", "sdim_record_value_rows")
        with self.gpu.current():
            self._own = [self.gpu.kernel("records", name) for name in ("sdim_record_fills", *names)]
            copy = self._memory.copy_of
            r = plan.relations
            self._record_args = RecordArgs(
                parts=copy(r.parts), many_parts=len(r.parts), ends=copy(r.ends), own=copy(r.own), constants=copy(r.constants),
                terms=copy(r.terms), factors=copy(r.factors), random=copy(plan.random), fills=len(plan.random),
                start=int(key[0]), gamma=int(key[1]), stream=rules.MAGIC_STREAM, q=q, nprime=self._args.nprime, value_bytes=value,
                fill_words=plan.noise.fill_words, records=plan.records, stride=self._stride)
        self._fill_items = rules.LANES * blocks

    def _draws(self) -> bool:
        return self.records.records > 0

    def _draw(self, piece, first: int, tiles: int, rows: int | None = None) -> None:
        plan, shots, two = self.records, tiles * self.plan.shots, self.records.dimension == 2
        column = tiles * self._column
        found = piece.columns
        self._draw_events(piece, first, tiles, found, column * plan.many_relations, (1, shots) if two else (self._dtype.itemsize, column))
        args = RecordArgs.from_buffer_copy(self._record_args)
        args.found, args.made, args.column = found, found + column * plan.many_relations, column
        args.groups, args.first_group = shots // 64, first * self.plan.shots // 64
        args.rows = piece.rows if rows is None else rows
        fills, sums, turn = self._own
        for kernel, items in ((fills, self._fill_items * args.groups), (sums, args.groups if two else shots),
                              (turn, (shots // 32 if two else shots) * -(-plan.records // _ROW_RECORDS))):
            args.items = items
            _gpu.launch(self.gpu, kernel, args, piece.stream)


class GpuRecordStream(GpuStream):
    """The records of a circuit and a seed, as `RecordShots` gives them. In the other results they are the detectors."""

    def __init__(self, circuits: list, n: int, q: int, seed, gpu: _gpu.Device | None = None, plan: GpuRecordPlan | None = None):
        plan = record_plan(circuits, n, q) if plan is None else plan
        super().__init__(RecordTiles(plan, _stream_key(seed), gpu), (plan.records, 0))

    def sample(self, shots: int, dtype=np.int64, bit_packed: bool = False) -> np.ndarray:
        """The next `shots` rows of records."""
        return super().sample(shots, dtype, bit_packed)[0]
