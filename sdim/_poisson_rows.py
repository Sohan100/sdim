"""
The native rows of a model, without the arrays of an EventPlan.

This is all that a DEM sampler with the C++ extension needs before its first shot, so the module is small:
`sdim._poisson_build` is imported when something asks for it.
"""

from __future__ import annotations

import functools

from . import _backend
from . import _poisson_plan as rules
from ._model_store import ModelStore, TableStore
from ._poisson_rates import RATE_BITS


def _rate_words(probability: float, q: int) -> tuple:
    """`_rate_words` of `sdim._poisson_build`, which the native builder asks where its precision does not settle a rate."""
    from . import _poisson_build

    return _poisson_build._rate_words(probability, q)


def _slow_counts(low: int, middle: int, high: int) -> tuple:
    """`_slow_counts` of `sdim._poisson_build`, for a count table that the native code leaves to Python."""
    from . import _poisson_build

    return _poisson_build._slow_counts(low, middle, high)


@functools.lru_cache(maxsize=1)
def _error_mechanism() -> type:
    # sdim.dem is large, and a program without models does not import it.
    from .dem import ErrorMechanism

    return ErrorMechanism


@functools.lru_cache(maxsize=64)
def _plan_rules(q: int, shots: int) -> tuple:
    """The constants of the blocks, as in EventRules in native/src/poisson_rows.hpp."""
    limit = (rules.MAX_BLOCK_EVENTS << RATE_BITS) // shots
    return (rules.MAX_BLOCK_WORK // shots, limit >> 128, rules.RATE_SPAN_BITS, rules.CLASS_CELLS,
            rules.values_per_word(q))


@functools.lru_cache(maxsize=64)
def _row_rules(q: int, width: int, shots: int = 0) -> tuple | None:
    """What the native EventRows of a model needs besides its mechanisms and its seed, or None for a size without one. `shots` are those
    of a tile, by default as `tile_shots` says."""
    if not 0 < width <= 1 << 32 or not 1 < q < 1 << 31:
        return None
    shots = shots or rules.tile_shots(width, q)
    return shots, _plan_rules(q, shots), rules.row_bytes(width, q), -pow(q, -1, 1 << 32) % (1 << 32) if q % 2 else 0


def native_rows(dem, start: int, gamma: int, stream: int, held=None, tile: int = 0):
    """
    (q, width, shots, rows, copy): `rows` is the native EventRows of `build_plan(dem, False)`, made without the arrays of
    an EventPlan. For a model that holds a list, `copy` is what `unpacked_columns` of sdim._native makes the columns of
    a ModelStore from. It is None for one that holds a ModelStore or a TableStore. None for a model that `build_plan` refuses, and
    for a list with a table or with anything else than plain floats and ints. `held` is what the model holds, for a caller that has
    read it. `tile` is the shots of a tile, a power of two up to rules.MOST_TILE_SHOTS, for a caller that has a law to keep and
    no rows. By default it is that of `build_plan`.
    """
    if held is None:
        held = dem.__dict__.get("mechanisms")
    native = _backend._native()
    if native is None:
        return None
    q = dem.dimension
    tables = None
    if type(held) is TableStore:
        # The count tables have no room for the events of a longer tile (see MAX_MEAN of sdim._poisson_tables).
        if held.q != q or tile:
            return None
        tables = held.table_arrays()
    elif type(held) is not ModelStore and type(held) is not list:
        return None
    width = dem.num_detectors + dem.num_observables
    made = _row_rules(q, width, tile)
    if made is None:
        return None
    shots, limits, stride, nprime = made
    sources, limit, span, cells, values = limits
    if type(held) is not list:
        rows = native.event_rows_of_model(held.columns(), q, width, shots, sources, limit, span, cells, values,
                                          _rate_words, _slow_counts, stride, start, gamma, stream, nprime, tables)
        copy = None
    else:
        rows, copy = native.event_rows_of_list(held, _error_mechanism(), q, width, shots, sources, limit, span,
                                              cells, values, _rate_words, _slow_counts, stride, start, gamma,
                                              stream, nprime) or (None, None)
    return None if rows is None else (q, width, shots, rows, copy)
