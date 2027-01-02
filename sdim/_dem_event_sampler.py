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
from . import _poisson_plan as rules
from ._locks import alone_under_lock, under_lock
from ._model_store import ModelStore, TableStore
from ._poisson_rows import native_rows
from .dem import (
    CompiledDemSampler,
    DetectorErrorModel,
    ErrorMechanism,
    SparseDetectors,
    _bit_packed_rows,
    _check_bit_packed,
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

# A call for so few shots, those of a tile, and bytes of detectors tries `FirstRows.sample_small`.
_SMALL_SHOTS, _SMALL_BYTES = 1024, 1 << 16
_BYTES = np.dtype(np.uint8)
# About the time that a shot and an event of sparse rows take, and the work that is worth a thread.
_SPARSE_SHOT_NS, _SPARSE_EVENT_NS, _SPARSE_THREAD_NS = 20, 20, 500_000
# Without the C++ extension sparse rows are made from dense or packed rows of about this many bytes at a time.
_SPARSE_PIECE_BYTES = 1 << 22
# The types of the rows of a tile by the bytes of a value.
_ROW_TYPES = {n: np.dtype(f"u{n}") for n in (1, 2, 4)}


def _native_key(seed) -> tuple | None:
    """The key of the stream of an int or a SeedSequence, or None without sdim._native and for any other seed."""
    native = _backend._native()
    if native is None:
        return None
    if type(seed) is int:
        return native.seed_stream_key(seed)
    return tuple(map(int, _stream_key(seed))) if type(seed) is np.random.SeedSequence else None


class SmallCalls:
    """What a stream of `native_rows` holds, and its small calls."""

    _next = 0

    def _hold(self, dem, key: tuple, made: tuple) -> None:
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
        detectors, observables = self._columns
        made = rows.sample_new(first, shots, _BYTES if bit_packed else dtype, detectors, observables, bit_packed, self._isa)
        if made is not None:
            self._next = first + shots
        return made


class FirstRows(SmallCalls):
    """The stream of a new sampler. It becomes an `_EventRows` when something asks for more than calls on one thread."""

    def sample_alone(self, shots: int, dtype, bit_packed: bool) -> tuple | None:
        """
        `sample` on this thread, or None with nothing changed for a call that `_EventRows` should take. The caller holds the
        lock of its sampler, as for `sample_small`.
        """
        q, width, size, rows = self._made[:4]
        least = 1 if q == 2 else rules.value_bytes(q)
        if type(shots) is not int or shots < 1 or dtype.kind not in "iu" or dtype.itemsize < least or q > 2 and bit_packed:
            return None
        nd, no = columns = self._columns
        if bit_packed:
            nd, no = (nd + 7) // 8, (no + 7) // 8
        first, stop, bytes_ = self._next, self._next + shots, nd * dtype.itemsize
        end = -(-stop // size)
        work = ((end - first // size) * rules.tile_ns(size, rules.row_bytes(width, q), rows.blocks, rows.events)
                + rules.BYTE_NS * shots * bytes_)
        if work >= rules.SERIAL_NS or end * max(1, rows.blocks) > rules.MAX_PAIRS:
            return None
        # Native-width results can go straight to fresh arrays, including across tile boundaries.
        if not bit_packed and dtype.itemsize == least and shots * max(1, nd, no) < _SMALL_BYTES:
            sample = getattr(rows, "sample_residues", None)
            made = sample(first, shots, dtype, nd, no, False, self._isa) if sample is not None else None
            if made is not None:
                self._next = stop
                return made
        det, warm = _backend.output_empty_warm((shots, nd), dtype)
        obs = _backend.output_empty((shots, no), dtype)
        write = _backend.write_of(bytes_, shots * bytes_) if warm else _backend.WRITE_ALL
        rows.sample(first, 0, shots, det, obs, *columns, bit_packed, write, self._isa)
        self._next = stop
        return det, obs

    def __getattr__(self, name):
        # Both classes keep the same attributes, so another thread can be in a small call or do the same here.
        self.__class__ = _EventRows
        return getattr(self, name)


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


class _EventRows(SmallCalls, kernel.EventStream):
    """An `EventStream` that writes to arrays of the caller."""

    # What `EventStream.__init__` sets, for the streams of `native_rows`. The cached properties are for later calls.
    _stream, _next, _kept, _tile_ns = rules.DEM_STREAM, 0, (-1, None), None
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
        return _ROW_TYPES[1 if q == 2 else rules.value_bytes(q)]

    def __init__(self, dem, seed, plan=None, made: tuple | None = None):
        # `made` is (key, rows) of `native_rows`, or (None, None) to build the plan without trying that call.
        key, made = made or (None if plan is not None else _native_key(seed), None)
        if made is None and key is not None and type(dem.__dict__.get("mechanisms")) in _STORES:
            made = native_rows(dem, *key, rules.DEM_STREAM)
        if made is None:
            super().__init__(dem, seed, plan=plan)
            return
        self._hold(dem, key, made)

    def fill(self, det, obs, bit_packed: bool, write: int = kernel._WRITE_ALL) -> None:
        """Writes the next len(det) shots to every row of two C-contiguous arrays of one type."""
        if kernel._TILES is None and (self._rows is None or self.plan.dimension > 2 and det.dtype.itemsize < self._dtype.itemsize):
            kernel._tiles()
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


# The classes of mechanisms that are arrays, which never change.
_STORES = (ModelStore, TableStore)


def _fixed(held, dimension) -> bool:
    """Whether `held` is a store whose mechanisms and tables fit this dimension, so that nobody has to check or copy them."""
    return type(held) is ModelStore or type(held) is TableStore and held.q == dimension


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


def _rows_of(dem, seed, made: tuple | None = None) -> _EventRows | None:
    """The stream of a model, or None for one that keeps the default walk. `made` is for `_EventRows`."""
    q = dem.dimension
    if type(q) is not int or not 2 <= q < 1 << 31:
        return None
    try:
        return _EventRows(dem, seed, made=made)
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
    made = None if key is None else native_rows(dem, *key, rules.DEM_STREAM)
    return None if made is None else _EventRows(dem, seed, made=(key, made))


def sample_model(dem, shots: int, seed, dtype, postselect, bit_packed: bool) -> tuple | None:
    """`DetectorErrorModel.sample` for its checked `shots`, `dtype` and `bit_packed`, or None for the default walk."""
    dem = _with_number(dem)
    rows = _copied_rows(dem, seed)
    if rows is None:
        if not _fixed(dem.__dict__.get("mechanisms"), dem.dimension):
            # Raises for a wrong table, as the default walk does, before the plan reads it. The tables of a store are checked.
            dem._table_arrays(mixed=True)
        rows = _rows_of(dem, seed)
    if rows is None:
        return None
    sampler = object.__new__(EventDemSampler)
    sampler._set(dem, seed, dtype, False, rows, None)
    return sampler.sample(shots, postselect=postselect, bit_packed=bit_packed)


def native_stream(dem, held, seed) -> FirstRows | None:
    """
    The stream of a model that holds `held`, from one native call, with a copy of a plain list of mechanisms. None without
    sdim._native and for a model or a seed that this call does not take.
    """
    q, sizes = dem.dimension, (dem.num_detectors, dem.num_observables)
    if type(held) not in _STORES and type(held) is not list or type(q) is not int or not 2 <= q < 1 << 31:
        return None
    if type(sizes[0]) is not int or type(sizes[1]) is not int or min(sizes) < 0:
        return None
    key = _native_key(seed)
    made = None if key is None else native_rows(dem, *key, rules.DEM_STREAM, held)
    if made is None:
        return None
    rows = FirstRows()
    rows._hold(dem, key, made)
    return rows


def _own_seed(seed):
    """
    The seed for a sampler that reads it again later: an int, or a SeedSequence that shares nothing with the caller's seed.

    A SeedSequence keeps the list or the array it is made from, so it is copied as a whole, with the state it has now.
    """
    if type(seed) is int:
        return seed
    try:
        return copy.deepcopy(seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed))
    except (TypeError, ValueError):
        return seed     # not a seed: the default walk says so, after its checks of the model


def start(sampler, dem, seed, dtype, fast: bool) -> bool:
    """Makes a new `CompiledDemSampler` an `EventDemSampler`. False, with nothing changed, for the default walk."""
    dtype = _sample_dtype(dtype, dem.dimension)
    # The default walk behind the sampler is made later, from the same seed. None becomes one fresh entropy for both.
    seed = _own_seed(seed)
    # A signal handler or another thread can read `dem.mechanisms` at any step below. The model then holds a list, which can
    # be edited, in place of this store.
    held = dem.__dict__.get("mechanisms")
    try:
        rows = native_stream(dem, held, seed)
    except (TypeError, ValueError):
        if not _fixed(held, dem.dimension):
            raise
        rows = None         # the default walk samples the model or says what is wrong with it
    if rows is None:
        return _start_without_native(sampler, dem, seed, dtype, fast)
    sampler.__class__ = EventDemSampler
    sampler._set(dem, seed, dtype, fast, rows, None, held)
    return True


def _start_without_native(sampler, dem, seed, dtype, fast: bool) -> bool:
    """`start` for a model that its native call does not take, with its dtype and seed."""
    given, dem = dem, _with_number(dem)
    # The native call has refused the model as it was given, so only one with another dimension tries it here.
    tried = (None, None) if dem is given else None
    # The arrays of a store never change. A list can change later, so the stream comes with a copy of it. Where it does not,
    # the default walk packs the list now. It comes before the plan, which does not check the tables, so both routes refuse
    # the same models with the same errors.
    rows = None if tried else _copied_rows(dem, seed)
    # Building a composite plan can expose dem.mechanisms as a mutable list.
    # Retain the store seen here through the end of construction.
    held = None if rows is not None else dem.__dict__.get("mechanisms")
    keeps = rows is not None or _fixed(held, dem.dimension)
    try:
        default = None if keeps else _DefaultSampler(dem, seed, dtype)
    except ValueError:
        if not fast:
            raise
        return False        # the fast walk reports the error in its own order
    rows = rows or _rows_of(dem, seed, tried)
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

    def _set(self, dem, seed, dtype, fast: bool, rows, default, held=None) -> None:
        self._dtype = dtype
        self._dimension = dem.dimension
        self._num_detectors, self._num_observables = dem.num_detectors, dem.num_observables
        self._fast = True if fast else None
        if rows._rows is None:
            kernel._tiles()     # the fallback needs them under the sampler lock
        self._events = rows
        # The model for the lists and for the default walk: the arrays of a store, which never change, or a list of its own.
        store = rows.copy
        if store is None:
            store = held if type(held) in _STORES else dem.__dict__.get("mechanisms")
        self._model_args = store, seed
        self._default_made = default
        # What `_fired_lists` returns, made on first use.
        self._lists_made = None
        self._lock = threading.RLock()
        self._made_lock = threading.RLock()

    def sample(self, shots: int, return_fired: bool = False, *, postselect=None, bit_packed: bool = False):
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if bit_packed:
            _check_bit_packed(self._dimension)
        if postselect is not None or return_fired:
            return self._sample_more(shots, return_fired, postselect, bit_packed)
        if 0 < shots <= _SMALL_SHOTS:
            width = self._num_detectors
            if bit_packed:
                width >>= 3
            elif self._dtype is not _BYTES:
                width *= self._dtype.itemsize
            if shots * width < _SMALL_BYTES:
                result = alone_under_lock(self._lock, self._events.sample_small, shots, self._dtype, bool(bit_packed))
                if result is not None:
                    return result
        events = self._events
        if type(events) is FirstRows:
            result = alone_under_lock(self._lock, FirstRows.sample_alone, events, shots, _BYTES if bit_packed else self._dtype,
                                      bool(bit_packed))
            if result is not None:
                return result
            events.__class__ = _EventRows
        return alone_under_lock(self._lock, events.sample, shots, self._dtype, bool(bit_packed))

    def _place(self) -> int:
        """Where the stream is, for `_go_to`. The caller holds the lock of what draws from this sampler."""
        return self._events._next

    def _go_to(self, place: int | None) -> None:
        """Back to a `_place`, or to the start of the stream for None."""
        self._events._next = place or 0

    def _given_seed(self):
        """The seed of the sampler."""
        return self._model_args[1]

    def _refuse_fast(self, what: str) -> None:
        """The events offer every call with fast=True."""

    def _model(self) -> DetectorErrorModel:
        """A model of the sampler's own. The caller's can have made its list since then and changed it."""
        store = self._model_args[0]
        if type(store) is bytes:
            store = ModelStore.copied(_backend._native().unpacked_columns(store))
            self._model_args = store, self._model_args[1]
        elif type(store) in _STORES:
            # Share the immutable columns, but give this model a private list cache.
            # The original model can have materialized then edited its list.
            store = store.copy()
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

    def _sample_more(self, shots: int, return_fired: bool, postselect, bit_packed: bool) -> tuple:
        """`sample` with `return_fired` or `postselect`, for arguments that it has checked."""
        if bit_packed:
            result = self.sample(shots, return_fired, postselect=postselect)
            return (_bit_packed_rows(result[0]), _bit_packed_rows(result[1])) + tuple(result[2:])
        if postselect is not None:
            mask = _postselect_indices(postselect, self._num_detectors)
            # Arrays that own their data, so that the kept rows shrink them in place.
            with _backend._without_pool():
                result = self.sample(shots, return_fired)
            return _postselected(result, mask)
        return self._with_lists(shots, lambda: self._events.sample(shots, self._dtype))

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
