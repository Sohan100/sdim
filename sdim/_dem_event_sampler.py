"""
The DEM sampler on the noise events of `sdim._poisson_kernel`, which `sdim._streams.EVENTS` turns on.

`sdim.dem` hands over here when that is true and the chain walk is off: `DetectorErrorModel.sample`
calls `sample_model`, a `CompiledDemSampler` becomes an `EventDemSampler`, and `Program` keeps a `ModelEvents` for
`method="dem"`. The rows have the law of the default walk
and come from another random stream, so a seed gives other rows. `docs/design/noise-events.md` has the law and the streams.

The lists of the mechanisms that fired come from the same events (`sdim._poisson_fired`), so a call with `return_fired`
has the rows of one without it.

A model that the events do not take keeps the default walk: one with a probability below 0 or above 1, which that walk
reads as never and always, and one that it refuses with its own error. So do the shots with a given number of faults.
"""

from __future__ import annotations

import copy
import functools
import operator
import threading

import numpy as np

from . import _backend
from . import _poisson_kernel as kernel
from ._locks import alone_under_lock, under_lock
from ._model_store import ModelStore
from ._poisson_plan import DEM_STREAM, value_bytes
from ._poisson_rows import native_rows
from .dem import (
    CompiledDemSampler,
    DetectorErrorModel,
    ErrorMechanism,
    SparseDetectors,
    _bit_packed_rows,
    _check_bit_packed,
    _fresh_seed,
    _is_sequence,
    _plain_seed,
    _join_sparse,
    _no_sparse,
    _packed_nonzeros,
    _postselect_indices,
    _postselected,
    _run_tasks,
    _sample_dtype,
    _sparse_from_counts,
    _sparse_rows,
    _sparsify,
    _stream_key,
)

# About the time that a shot and an event of sparse rows take, and the work that is worth a thread.
_SPARSE_SHOT_NS, _SPARSE_EVENT_NS, _SPARSE_THREAD_NS = 20, 20, 500_000
# Without the C++ extension sparse rows are made from dense or packed rows of about this many bytes at a time.
_SPARSE_PIECE_BYTES = 1 << 22
# The types of the rows of a tile by the bytes of a value.
_ROW_TYPES = {n: np.dtype(f"u{n}") for n in (1, 2, 4)}
# Calls of at most this many shots, those of a tile, try `_EventRows.sample_small`.
_SMALL_SHOTS = 1024
_BYTES = np.dtype(np.uint8)


class _DefaultSampler(CompiledDemSampler):
    """A `CompiledDemSampler` that draws the default walk whatever the switches say."""


class _NativePlan:
    """What an `EventStream` reads of its plan when a native EventRows holds the arrays."""

    __slots__ = ("dimension", "width", "shots", "_rows")

    def __init__(self, dimension: int, width: int, shots: int, rows):
        self.dimension, self.width, self.shots, self._rows = dimension, width, shots, rows

    @property
    def blocks(self) -> range:
        return range(self._rows.blocks)

    @property
    def mean(self) -> np.ndarray:
        """One row for all blocks: the limbs of the mean number of events of a shot, to the precision of a double."""
        events = self._rows.events
        return np.array([[0, int(events % 1 * 2 ** 64), int(events)]], dtype=np.uint64)


def _native_key(seed) -> tuple | None:
    """The key of the stream of an int or a SeedSequence, or None without sdim._native and for any other seed."""
    native = _backend._native()
    if native is None:
        return None
    if type(seed) is int:
        # The native one takes 64 bits. A seed that this module drew for None has up to 128.
        return native.seed_stream_key(seed) or (_stream_key(seed) if seed > 0 else None)
    return tuple(map(int, _stream_key(seed))) if _is_sequence(seed) else None


class _EventRows(kernel.EventStream):
    """An `EventStream` that writes to arrays of the caller."""

    # What `EventStream.__init__` sets, for the streams of `native_rows`. The cached properties are for later calls.
    _stream, _next, _kept, _tile_ns = DEM_STREAM, 0, (-1, None), None
    _nprime = None      # of the numba kernel
    _made = None
    # The columns of the list of the model, as sdim._native packs them, or None for a stream that was made another way.
    copy = None

    @functools.cached_property
    def plan(self) -> _NativePlan:
        return _NativePlan(*self._made[:4])

    @functools.cached_property
    def _stride(self) -> int:
        q, width = self._made[:2]
        return (width + 7) // 8 if q == 2 else width

    @functools.cached_property
    def _dtype(self) -> np.dtype:
        q = self._made[0]
        return _ROW_TYPES[1 if q == 2 else value_bytes(q)]

    def __init__(self, dem, seed, plan=None, made: tuple | None = None):
        key, made = made or (None if plan is not None else _native_key(seed), None)
        if made is None and key is not None and type(dem.__dict__.get("mechanisms")) is ModelStore:
            made = native_rows(dem, *key, DEM_STREAM)
        if made is None:
            super().__init__(dem, seed, plan=plan)
            return
        self._made, self._rows, self.copy = made, made[3], made[4]
        self._start, self._gamma = key
        self._columns = (dem.num_detectors, dem.num_observables)
        self._lock = threading.RLock()
        self._isa = _backend.native_isa()

    def sample_small(self, shots: int, dtype, bit_packed: bool) -> tuple | None:
        """
        `sample` for a small call, by one native call that makes the arrays. None if it does not take them. The caller holds
        the lock of its sampler, so that no other call uses this stream.
        """
        rows = self._rows
        if rows is None:
            return None
        first = self._next
        made = rows.sample_new(first, shots, _BYTES if bit_packed else dtype, *self._columns, bit_packed, self._isa)
        if made is not None:
            self._next = first + shots
        return made

    def fill(self, det, obs, bit_packed: bool, write: int = kernel._WRITE_ALL) -> None:
        """Writes the next len(det) shots to every row of two C-contiguous arrays of one type."""
        return alone_under_lock(self._lock, self._fill, det, obs, bit_packed, write)

    def _fill(self, det, obs, bit_packed: bool, write: int) -> None:
        """`fill` with the lock held."""
        shots, plan, dtype = len(det), self.plan, det.dtype
        if not shots:
            return
        if self._rows is None or plan.dimension > 2 and dtype.itemsize < self._dtype.itemsize:
            self._write(det, obs, bit_packed)
            return
        size, columns = plan.shots, self._columns
        first, stop = self._next, self._next + shots
        self._check(-(-stop // size))
        begin, tiles = first // size, -(-stop // size) - first // size

        def task(lo, hi):
            self._rows.sample(first, max(0, (begin + lo) * size - first), min(shots, (begin + hi) * size - first),
                              det, obs, *columns, bit_packed, write, self._isa)

        if tiles == 1:
            task(0, 1)
        else:
            # A tile that an earlier call began is kept, so only the other tiles are drawn.
            drawn = tiles - (first % size > 0)
            work = drawn * self._tile_cost() + kernel._BYTE_NS * shots * det.shape[1] * dtype.itemsize
            self._share(task, tiles, work, None)
        # Only here, so a call that raised above leaves the stream as it was.
        self._next = stop

    def sparse(self, shots: int, dtype, way: int = 0) -> tuple | None:
        """
        The next `shots` shots as (sparse, obs), the rows of `sample`, or None without a native EventRows. `way` is 1 to draw
        from the events, 2 through dense rows, and 0 for the faster one. A call from the events costs what they do and little
        for each shot, and nothing for a detector without one.
        """
        return alone_under_lock(self._lock, self._sparse, shots, dtype, way)

    def _sparse(self, shots: int, dtype, way: int) -> tuple | None:
        """`sparse` with the lock held."""
        rows = self._rows
        if rows is None:
            return None
        size, columns = self.plan.shots, self._columns
        first, stop = self._next, self._next + shots
        self._check(-(-stop // size))
        threads = 1
        if shots > size:
            tiles = -(-stop // size) - first // size
            threads = min(kernel.thread_count(), tiles, int(shots * (_SPARSE_SHOT_NS + _SPARSE_EVENT_NS * rows.events)
                                                           / _SPARSE_THREAD_NS))
        if threads <= 1:
            offsets, found, values, obs = rows.sparse(first, shots, dtype, *columns, way, self._isa)
            sparse = SparseDetectors(offsets, found, values)
        else:
            parts = min(tiles, 4 * threads)
            begin = first // size
            edges = [first] + [(begin + tiles * i // parts) * size for i in range(1, parts)] + [stop]
            made = [None] * parts

            def task(i):
                made[i] = rows.sparse(edges[i], edges[i + 1] - edges[i], dtype, *columns, way, self._isa)

            _run_tasks(task, parts, threads)
            sparse = _join_sparse([SparseDetectors(*part[:3]) for part in made], dtype)
            obs = np.concatenate([part[3] for part in made])
        self._next = stop
        return sparse, obs

def _model_of(store: ModelStore | list, dimension: int, num_detectors: int, num_observables: int) -> DetectorErrorModel:
    """A model with these mechanisms, without labels."""
    model = object.__new__(DetectorErrorModel)
    model.__dict__.update(dimension=dimension, num_detectors=num_detectors, num_observables=num_observables,
                          mechanisms=store, approximate=False)
    return model


def _with_number(dem) -> DetectorErrorModel:
    """The model itself, or one on the same mechanisms if its dimension is a text or another number that the default walk reads."""
    if type(dem.dimension) is int:
        return dem
    try:
        q = int(dem.dimension)
    except (TypeError, ValueError, OverflowError):
        return dem
    return _model_of(dem.mechanisms, q, dem.num_detectors, dem.num_observables)


def _copied(dem) -> DetectorErrorModel:
    """A model with copies of the mechanisms of a list, which the caller of a sampler may change later."""
    mechanisms = [ErrorMechanism(m.probability, [dict(g) for g in m.generators], table=m.table) for m in dem.mechanisms]
    return _model_of(mechanisms, dem.dimension, dem.num_detectors, dem.num_observables)


def _rows_of(dem, seed) -> _EventRows | None:
    """The stream of a model, or None for one that keeps the default walk."""
    q = dem.dimension
    if type(q) is not int or not 2 <= q < 1 << 31:
        return None
    try:
        return _EventRows(dem, seed)
    except (TypeError, ValueError):
        # The default walk samples the model or says what is wrong with it. A TypeError comes from a probability that is
        # no number.
        return None


class ModelEvents:
    """A model with its plan, for the streams of many seeds: what `Program.sample_detectors(method="dem")` keeps."""

    def __init__(self, dem, plan):
        self._dem = dem
        self._plan = plan

    @classmethod
    def of_model(cls, dem) -> ModelEvents | None:
        """None for a model that keeps the default walk."""
        dem = _with_number(dem)
        q = dem.dimension
        if type(q) is not int or not 2 <= q < 1 << 31:
            return None
        try:
            from ._poisson_build import build_plan

            return cls(dem, build_plan(dem))
        except (TypeError, ValueError):
            return None

    def rows(self, seed: int) -> _EventRows:
        """The rows of `DetectorErrorModel.sample` for this seed."""
        return _EventRows(self._dem, seed, self._plan)


def _copied_rows(dem, seed) -> _EventRows | None:
    """The stream of a model with a plain list, with a copy of the list, or None for one that needs the checks below."""
    q, sizes = dem.dimension, (dem.num_detectors, dem.num_observables)
    if type(dem.__dict__.get("mechanisms")) is not list or type(q) is not int or not 2 <= q < 1 << 31:
        return None
    if type(sizes[0]) is not int or type(sizes[1]) is not int or min(sizes) < 0:
        return None
    key = _native_key(seed)
    made = None if key is None else native_rows(dem, *key, DEM_STREAM)
    return None if made is None else _EventRows(dem, seed, made=(key, made))


def sample_model(dem, shots: int, seed, dtype, postselect, bit_packed: bool) -> tuple | None:
    """`DetectorErrorModel.sample` for its checked `shots`, `dtype` and `bit_packed`, or None for the default walk."""
    dem = _with_number(dem)
    seed = _fresh_seed() if seed is None else _plain_seed(seed)
    if type(seed) is not int and not _is_sequence(seed):
        try:
            seed = np.random.SeedSequence(seed)     # once for the call, and the native stream takes it
        except (TypeError, ValueError):
            pass        # not a seed: the default walk says so, after its checks of the model
    rows = _copied_rows(dem, seed)
    if rows is None:
        if type(dem.__dict__.get("mechanisms")) is not ModelStore:
            # Raises for a wrong table, as the default walk does, before the plan reads it. A store has no tables.
            dem._table_arrays(mixed=True)
        rows = _rows_of(dem, seed)
    if rows is None:
        return None
    sampler = object.__new__(EventDemSampler)
    sampler._set(dem, seed, dtype, False, rows, None)
    return sampler.sample(shots, postselect=postselect, bit_packed=bit_packed)


def _own_seed(seed):
    """
    The seed for a sampler that reads it again later: an int, or a SeedSequence that shares nothing with the caller's seed.

    A SeedSequence keeps the list or the array it is made from, so it is copied as a whole, with the state it has now.
    """
    if seed is None:
        return _fresh_seed()
    if type(seed) is not int:
        seed = _plain_seed(seed)
    if type(seed) is int:
        return seed
    try:
        return copy.deepcopy(seed if _is_sequence(seed) else np.random.SeedSequence(seed))
    except (TypeError, ValueError):
        return seed     # not a seed: the default walk says so, after its checks of the model


def start(sampler, dem, seed, dtype, fast: bool) -> bool:
    """Makes a new `CompiledDemSampler` an `EventDemSampler`. False, with nothing changed, for the default walk."""
    dtype = _sample_dtype(dtype, dem.dimension)
    dem = _with_number(dem)
    # The default walk behind the sampler is made later, from the same seed. None becomes one fresh entropy for both.
    seed = _own_seed(seed)
    # The arrays of a store never change. A list can change later, so the stream comes with a copy of it. Where it does not,
    # the default walk packs the list now. It comes before the plan, which does not check the tables, so both routes refuse
    # the same models with the same errors.
    rows = _copied_rows(dem, seed)
    # Building a composite plan can expose dem.mechanisms as a mutable list.
    # Retain the store seen here through the end of construction.
    held = None if rows is not None else dem.__dict__.get("mechanisms")
    keeps = rows is not None or type(held) is ModelStore
    try:
        default = None if keeps else _DefaultSampler(dem, seed, dtype)
    except ValueError:
        if not fast:
            raise
        return False        # the fast walk reports the error in its own order
    rows = rows or _rows_of(dem, seed)
    if rows is None:
        return False
    sampler.__class__ = EventDemSampler
    sampler._set(dem if keeps else _copied(dem), seed, dtype, fast, rows, default, held)
    return True


class EventDemSampler(CompiledDemSampler):
    """
    A `CompiledDemSampler` that draws its rows from noise events.

    Consecutive calls continue one stream, however the shots are split over them. `fast` is accepted: fast=True and
    fast=False draw the same rows and offer every call.

    The lists of a call with `return_fired` are read off the same events, so its rows are those of the call without it.
    Shots with a given number of faults and `apply_fired` go to a sampler of the default walk with the same model and seed.
    """

    def _set(self, dem, seed, dtype, fast: bool, rows: _EventRows, default, held=None) -> None:
        self._dtype = dtype
        self._dimension = dem.dimension
        self._num_detectors, self._num_observables = dem.num_detectors, dem.num_observables
        self._fast = True if fast else None
        self._events = rows
        # The model for the lists and for the default walk: the arrays of a store, which never change, or a list of its own.
        store = rows.copy
        if store is None:
            store = held if type(held) is ModelStore else dem.__dict__.get("mechanisms")
        self._model_args = store, seed
        self._default_made = default
        # What `_fired_lists` returns, made on first use.
        self._lists_made = None
        self._lock = threading.RLock()
        self._made_lock = threading.RLock()

    def _model(self) -> DetectorErrorModel:
        """A model of the sampler's own. The caller's can have made its list since then and changed it."""
        store = self._model_args[0]
        if type(store) is bytes:
            store = ModelStore.copied(_backend._native().unpacked_columns(store))
            self._model_args = store, self._model_args[1]
        elif type(store) is ModelStore:
            # Share the immutable columns, but give this model a private list cache.
            # The original model can have materialized then edited its list.
            store = ModelStore(*store.columns(), store.sources)
        return _model_of(store, self._dimension, self._num_detectors, self._num_observables)

    def _default(self) -> _DefaultSampler:
        """The sampler of the default walk with the same model and seed, made on first use."""
        made = self._default_made
        if made is None:
            def make():
                if self._default_made is None:
                    self._default_made = _DefaultSampler(self._model(), self._model_args[1], self._dtype)
                return self._default_made

            made = under_lock(self._made_lock, make)
        return made

    def _fired_lists(self) -> tuple:
        """The `FiredLists` of the model, made on first use, and an `EventStream` with the arrays of its plan."""
        made = self._lists_made
        if made is None:
            from ._poisson_fired import FiredLists

            def make():
                if self._lists_made is None:
                    model, stream = self._model(), self._events
                    if stream._made is not None:
                        # The native rows hold the arrays of the plan, and the lists read them.
                        stream = kernel.EventStream(model, 0)
                        stream._start, stream._gamma = self._events._start, self._events._gamma
                    self._lists_made = FiredLists(model, stream.plan), stream
                return self._lists_made

            made = under_lock(self._made_lock, make)
        return made

    # What the default walk keeps, for the calls that read it: files of errors, reports and shots of given fault counts.
    _fault_count = property(lambda self: self._default()._fault_count)
    _arrays = property(lambda self: self._default()._arrays)
    _fired_arrays = property(lambda self: self._default()._fired_arrays)
    _loose = property(lambda self: self._default()._loose)

    def _place(self) -> int:
        """Where the stream is, for `_go_to`. The caller holds the lock of what draws from this sampler."""
        return self._events._next

    def _go_to(self, place: int | None) -> None:
        """Back to a `_place`, or to the start of the stream for None."""
        self._events._next = place or 0

    def _given_seed(self):
        """The seed of the sampler."""
        return self._model_args[1]

    def _in_one_loop(self, task):
        """
        `task(events)` with the lock held, for a loop that draws from the `_EventRows` of the sampler and moves its place on.
        If the task raises, the stream is where it was before.
        """
        def run():
            before = self._events._next
            try:
                return task(self._events)
            except BaseException:
                self._events._next = before
                raise

        return alone_under_lock(self._lock, run)

    def _refuse_fast(self, what: str) -> None:
        """The events offer every call with fast=True."""

    def sample(self, shots: int, return_fired: bool = False, *, postselect=None, bit_packed: bool = False):
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if bit_packed:
            _check_bit_packed(self._dimension)
            if postselect is not None or return_fired:
                result = self.sample(shots, return_fired, postselect=postselect)
                return (_bit_packed_rows(result[0]), _bit_packed_rows(result[1])) + tuple(result[2:])
        if postselect is not None:
            mask = _postselect_indices(postselect, self._num_detectors)
            # Arrays that own their data, so that the kept rows shrink them in place.
            with _backend._without_pool():
                result = self.sample(shots, return_fired)
            return _postselected(result, mask)
        if return_fired:
            return self._with_lists(shots, lambda: self._events.sample(shots, self._dtype))
        if 0 < shots <= _SMALL_SHOTS and shots * (self._num_detectors >> 3 if bit_packed else self._num_detectors
                                                  * self._dtype.itemsize) < kernel._SMALL_BYTES:
            result = alone_under_lock(self._lock, self._events.sample_small, shots, self._dtype, bool(bit_packed))
            if result is not None:
                return result
        return alone_under_lock(self._lock, self._events.sample, shots, self._dtype, bool(bit_packed))

    def _sample_rows(self, det, obs, packed) -> None:
        alone_under_lock(self._lock, self._events.fill, det, obs, packed is not None)

    def _with_lists(self, shots: int, draw) -> tuple:
        """The rows that draw() takes off the stream, which are the next `shots` shots, and the mechanisms that fired in them."""
        events = self._events
        lists, stream = self._fired_lists()

        def both():
            first = events._next
            try:
                rows = draw()
                return *rows, lists.draw(stream, first, shots)
            except BaseException:
                events._next = first
                raise

        return alone_under_lock(self._lock, both)

    def _sample_sparse(self, shots: int, return_fired: bool) -> tuple:
        if return_fired:
            return self._with_lists(shots, lambda: self._sparse(shots))
        return alone_under_lock(self._lock, self._sparse, shots)

    def _sparse(self, shots: int) -> tuple:
        """The next `shots` shots as (sparse, obs). The caller holds the lock."""
        dtype = self._dtype
        made = self._events.sparse(shots, dtype)
        if made is not None:
            return made
        obs = np.empty((shots, self._num_observables), dtype=dtype)
        parts = []
        bits = self._dimension == 2
        width = (self._num_detectors + 7) // 8 if bits else self._num_detectors * dtype.itemsize
        step = max(1, _SPARSE_PIECE_BYTES // max(1, width * self._events.plan.shots)) * self._events.plan.shots
        # Restore the stream if drawing the pieces or joining them fails.
        before = self._events._next
        try:
            for lo in range(0, shots, step):
                part = obs[lo:lo + step]
                if bits:
                    packed, ones = self._events.sample(len(part), bit_packed=True)
                    part[...] = np.unpackbits(ones, axis=1, count=self._num_observables, bitorder="little")
                    offsets, columns = _packed_nonzeros(packed)
                    parts.append(_sparse_from_counts(np.diff(offsets), columns, np.ones(len(columns), dtype)))
                else:
                    det = np.empty((len(part), self._num_detectors), dtype=dtype)
                    self._events.fill(det, part, False)
                    parts.append(_sparsify(det))
            if not parts:
                return _no_sparse(shots, dtype), obs
            return parts[0] if len(parts) == 1 else _join_sparse(parts, dtype), obs
        except BaseException:
            self._events._next = before
            raise

    def fault_count_distribution(self, *window: int, kmin: int | None = None, kmax: int | None = None):
        return self._default().fault_count_distribution(*window, kmin=kmin, kmax=kmax)

    def sample_with_fault_count(self, k: int, shots: int, return_fired: bool = False, *, postselect=None):
        return self._default().sample_with_fault_count(k, shots, return_fired, postselect=postselect)

    def apply_fired(self, fired, dtype=None):
        return self._default().apply_fired(fired, dtype)
