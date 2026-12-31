"""
The part of the DEM sampler on noise events that a sampler with the C++ extension needs up to its first rows.

`sdim.dem` imports it at the end of its own import, so the module is small. The rest is in `sdim._dem_event_sampler`,
which the first call that needs it imports.
"""

from __future__ import annotations

import copy
import operator
import os
import sys
import threading

import numpy as np

from . import _backend
from ._locks import LOADING, alone_under_lock, under_lock
from ._model_store import ModelStore
from . import _poisson_plan as rules
from ._poisson_rows import native_rows
from .dem import CompiledDemSampler, _check_bit_packed, _sample_dtype, _stream_key

# A call for so few shots, those of a tile, and bytes of detectors tries `FirstRows.sample_small`.
_SMALL_SHOTS, _SMALL_BYTES = 1024, 1 << 16
_BYTES = np.dtype(np.uint8)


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
        made = rows.sample_new(first, shots, _BYTES if bit_packed else dtype, *self._columns, bit_packed, self._isa)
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
        det, warm = _backend.output_empty_warm((shots, nd), dtype)
        obs = _backend.output_empty((shots, no), dtype)
        write = _backend.write_of(bytes_, shots * bytes_) if warm else _backend.WRITE_ALL
        rows.sample(first, 0, shots, det, obs, *columns, bit_packed, write, self._isa)
        self._next = stop
        return det, obs

    def __getattr__(self, name):
        # Both classes keep the same attributes, so another thread can be in a small call or do the same here.
        self.__class__ = _rest()._EventRows
        return getattr(self, name)


# `sdim._dem_event_sampler` once a thread has loaded it to its last line.
_whole = None


def _rest():
    """
    `sdim._dem_event_sampler`. The first call loads it, and no thread holds another lock of sdim during that call.

    Otherwise a signal handler of the thread that is loading could wait for that lock, and its holder for the load. So a
    call that takes a lock and can need the module below it calls `_rest` first (tests/test_late_load.py checks this).
    Only a signal handler that needs the module can hold the locks of the call that it interrupted. That does no harm, since
    the thread that is loading is then not the one that runs handlers.
    """
    return under_lock(LOADING, _load) if _whole is None else _whole


def _load():
    global _whole
    from . import _dem_event_sampler as module

    if not hasattr(module, "_WHOLE"):
        # A signal handler or a finalizer is here while this thread is in that import. What has not ended is loaded once more.
        package = sys.modules[__package__]
        for name in ("_poisson_kernel", "_dem_event_sampler"):
            if name not in vars(package):
                sys.modules.pop(f"{__package__}.{name}", None)
        from . import _dem_event_sampler as module
    _whole = module
    # Only now: a thread that finds one of these methods in the class holds the lock of a sampler when it asks for the module.
    for name, value in vars(module._Rest).items():
        if not name.startswith("__"):
            setattr(EventDemSampler, name, value)
    return module


# A fork first loads the module, or waits for the thread that is loading it: the child does not have that thread, and would
# wait forever for its import lock. The hook then holds nothing, since other hooks can wait for a thread that needs the
# module. It runs before that of `sdim.circuit`, which is older and lets no thread take a lock until the fork is over.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_rest)


class _Later:
    """An attribute of `EventDemSampler` that `_load` replaces by that of `_Rest` in `sdim._dem_event_sampler`."""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, owner=None):
        return vars(_rest()._Rest)[self.name].__get__(obj, owner)


def native_stream(dem, held, seed) -> FirstRows | None:
    """
    The stream of a model that holds `held`, from one native call, with a copy of a plain list of mechanisms. None without
    sdim._native and for a model or a seed that this call does not take.
    """
    q, sizes = dem.dimension, (dem.num_detectors, dem.num_observables)
    if type(held) is not ModelStore and type(held) is not list or type(q) is not int or not 2 <= q < 1 << 31:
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
        if type(held) is not ModelStore:
            raise
        rows = None         # the default walk samples the model or says what is wrong with it
    if rows is None:
        return _rest().start_without_native(sampler, dem, seed, dtype, fast)
    sampler.__class__ = EventDemSampler
    sampler._set(dem, seed, dtype, fast, rows, None, held)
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

    def sample(self, shots: int, return_fired: bool = False, *, postselect=None, bit_packed: bool = False):
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if bit_packed:
            _check_bit_packed(self._dimension)
        if postselect is not None or return_fired:
            return self._sample_more(shots, return_fired, postselect, bit_packed)
        if 0 < shots <= _SMALL_SHOTS and shots * (self._num_detectors >> 3 if bit_packed else self._num_detectors
                                                  * self._dtype.itemsize) < _SMALL_BYTES:
            result = alone_under_lock(self._lock, self._events.sample_small, shots, self._dtype, bool(bit_packed))
            if result is not None:
                return result
        events = self._events
        if type(events) is FirstRows:
            result = alone_under_lock(self._lock, FirstRows.sample_alone, events, shots, _BYTES if bit_packed else self._dtype,
                                      bool(bit_packed))
            if result is not None:
                return result
            # Without the lock, which a signal handler in the import of another thread can be waiting for.
            events.__class__ = _rest()._EventRows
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

    # The names of `_Rest` in sdim._dem_event_sampler.
    _sample_more = _Later()
    _in_one_loop = _Later()
    _model = _Later()
    _default = _Later()
    _fired_lists = _Later()
    _fault_count = _Later()
    _arrays = _Later()
    _fired_arrays = _Later()
    _loose = _Later()
    _sample_rows = _Later()
    _with_lists = _Later()
    _sample_sparse = _Later()
    _sparse = _Later()
    fault_count_distribution = _Later()
    sample_with_fault_count = _Later()
    apply_fired = _Later()
