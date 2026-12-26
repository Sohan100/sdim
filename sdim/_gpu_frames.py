"""
The frame sampler of circuits on a GPU, with the bytes of `ForwardShots`. Internal: nothing in sdim calls it yet.

`frame_plan` writes what the table of a `ForwardPlan` says as the arrays of an `EventPlan`. A noise gate is a source whose
rows are what the X and the Z of its qudits reach. So the kernels for error models draw most of a circuit, and those of
native/src/gpu/frames.cpp the rest: first events with uniform Paulis and stars, fills and constants.
"""

import copy
from typing import NamedTuple

import numpy as np

from . import _frame_forward as forward
from . import _gpu
from . import _poisson_plan as rules
from ._gpu_events import EventTiles, GpuStream
from ._poisson_build import (B_CELL, B_ENTRY, B_EVERY, B_FIRST, B_KIND, B_MANY, B_RANK, B_ROW, B_VALUES, B_WIDTH, BLOCK_FIELDS,
                             MASK_BITS, _limbs, _set_counts)
from ._poisson_rates import FIXED, LINE, ONCE, SPAN
from ._tasks import _stream_key

_FLIP, _PHASE, _ONE, _TWO, _FIRST = range(5)        # the forms of a ForwardPlan
_FILL_BLOCK = 1024
_MOST_ENTRIES = 1 << 28


class FramePlan(NamedTuple):
    """
    An `EventPlan` for a circuit, and more.

    `choice` has the kind of each noise gate, `choices` the kinds as frames.cpp reads them, and `factors` the exponents of the
    rows of the choice tables. `pairs` are the pair numbers of a tile. `fill_blocks` are the blocks of fills that reach a
    column, and `fill_rows` has for each of their fills 0 or 1 plus its row of `entries`. `constants` is the row of `entries`
    with the constants of the detectors and observables, or -1. `fill_words` are the words of a fill for 64 shots. The first
    `detectors` columns are detectors.
    """

    dimension: int
    width: int
    shots: int
    blocks: np.ndarray
    cells: np.ndarray
    counts: np.ndarray
    guide: np.ndarray
    entries: np.ndarray
    entry: np.ndarray
    choice: np.ndarray
    choices: np.ndarray
    factors: np.ndarray
    pairs: int
    fill_blocks: np.ndarray
    fill_rows: np.ndarray
    constants: int
    fill_words: int
    detectors: int


def _ranges(starts, sizes) -> np.ndarray:
    """starts[0] .. starts[0] + sizes[0] - 1, then the same for the next one."""
    ends = np.cumsum(sizes)
    return np.repeat(starts - ends + sizes, sizes) + np.arange(int(ends[-1]) if len(ends) else 0)


def _packed(target, value, q: int) -> np.ndarray:
    """Entries of lists, as `EventPlan.entry` has them."""
    target, value = np.asarray(target, np.uint64), np.asarray(value, np.uint64)
    if q == 2:
        return target << np.uint64(MASK_BITS) | np.uint64(1)
    if q % 2:
        value = (value << np.uint64(32)) % np.uint64(q)
    return value << np.uint64(32) | target


def frame_plan(circuits: list, n: int, q: int) -> FramePlan:
    """
    The arrays for circuits that run one after the other on n qudits.

    Raises:
        ValueError: For circuits that only the CPU can run: with detectors that are not linear in the records, with a gate that
            the forward sampler leaves to another one, or with too many places in the table.
    """
    # The numba twin has the blocks and the table as arrays.
    return arrays_of(forward.plan_of(circuits, n, q, use_native=False))


def arrays_of(plan) -> FramePlan:
    """The arrays for a `ForwardPlan` of the numba twin, or for None. It raises the errors of `frame_plan`."""
    if plan is None or plan.odd:
        raise ValueError("a GPU cannot run this circuit: it has a gate or a detector that is not linear")
    if not plan.make_table("places"):
        raise ValueError("a GPU cannot run this circuit: its table is too large")
    q, a = plan.q, plan.kernel_arrays()
    set_ends, places, coefs, sets, scales, fills, _ = a.table
    detectors, width = a.detectors, len(a.ends) - 1
    set_ends = np.asarray(set_ends, np.int64)
    column = np.asarray(places, np.int64)
    if q == 2:
        # The observables of a row of the frame sampler start at a new word.
        start = (detectors + 63) // 64 * 64
        column = np.where(column >= start, column - start + detectors, column)

    def lists(which, by) -> tuple:
        """The sizes and the entries of sets times factors."""
        sizes = set_ends[which + 1] - set_ends[which]
        if int(sizes.sum()) > _MOST_ENTRIES:
            raise ValueError("a GPU cannot run this circuit: its table is too large")
        at = _ranges(set_ends[which], sizes)
        return sizes, _packed(column[at], np.repeat(by, sizes) * coefs[at] % q if q > 2 else np.ones(len(at)), q)

    blocks = np.zeros((len(plan.blocks), BLOCK_FIELDS), np.int64)
    cells, row_sizes, entries, choice = [], [np.zeros(0, np.int64)], [np.zeros(0, np.uint64)], np.zeros(len(a.sites), np.int64)
    n_cells = n_rows = n_entries = 0
    choice[:] = a.sites[:, 3]
    for b, (form, words, first, count, every) in enumerate(a.blocks.tolist()):
        block, equal = blocks[b], plan.blocks[b][6]
        kinds = a.sites[first:first + count, 3]
        rank = {_FLIP: 1, _PHASE: 1, _ONE: 2}.get(form, 4)
        if form >= _FIRST:
            block[B_KIND] = ONCE
        elif rank == 1 and not every:
            block[B_KIND] = FIXED if q == 2 else LINE
        else:
            block[B_KIND] = SPAN
        block[[B_EVERY, B_VALUES, B_FIRST, B_MANY, B_CELL, B_RANK]] = every, words, first, count, -1, rank
        if not equal and not every:
            block[B_CELL] = n_cells
            cells.append(np.where(a.kinds[kinds, 0] != 0, ~np.uint64(0), a.keep[kinds] - np.uint64(1)))
            n_cells += count
        columns = slice(1, 2) if form == _PHASE else slice(0, rank)
        own, by = sets[first:first + count, columns].reshape(-1), scales[first:first + count, columns].reshape(-1)
        sizes, made = lists(np.asarray(own, np.int64), np.asarray(by, np.int64))
        if q == 2 and form < _FIRST:
            # Sources of as many entries each, where an entry has the bits of the exponents that add to its column.
            each = sizes.reshape(count, rank).sum(axis=1)
            wide = max(1, int(each.max(initial=0)))
            if count * wide > _MOST_ENTRIES:
                raise ValueError("a GPU cannot run this circuit: its table is too large")
            masks = np.zeros((count, wide), np.uint64)
            bit = np.repeat(np.tile(np.arange(rank), count), sizes).astype(np.uint64)
            source = np.repeat(np.arange(count), each)
            masks[source, _ranges(np.zeros(count, np.int64), each)] = made - np.uint64(1) | np.uint64(1) << bit
            block[[B_WIDTH, B_ENTRY]] = wide, n_entries
            entries.append(masks.reshape(-1))
            # The next lists start after these entries.
            row_sizes.append(np.array([count * wide]))
            n_rows += 1
            n_entries += count * wide
            continue
        block[B_ROW] = n_rows
        row_sizes.append(sizes)
        entries.append(made)
        n_rows += len(sizes)
        n_entries += len(made)

    own_cells = np.asarray(plan.cells, np.uint64)
    choices = a.kinds[:, 1:].copy()                     # rank, phase, stars, bits, first cell, first row
    choices[:, 4] += n_cells
    cells = np.concatenate([*cells, own_cells])
    means = np.array([_limbs(mean // plan.shots) for mean in plan.means], np.uint64).reshape(-1, 3)
    counts, guide = _set_counts(blocks, means, plan.shots)

    fills = np.asarray(fills, np.int64).reshape(-1, 3)
    fill_blocks, at = np.unique(fills[:, 0] // _FILL_BLOCK, return_inverse=True)
    fill_rows = np.zeros((len(fill_blocks), _FILL_BLOCK), np.uint32)
    fill_rows[at, fills[:, 0] % _FILL_BLOCK] = n_rows + 1 + np.arange(len(fills))
    sizes, made = lists(fills[:, 1], fills[:, 2])
    constants = [(c + which * detectors, value) for which, c, value in plan.constants]
    row_sizes += [sizes, np.array([len(constants)])]
    entries += [made, _packed([c for c, _ in constants], [value for _, value in constants], q)]
    entry = np.concatenate(entries)
    if q == 2 and width < 1 << 32 - MASK_BITS:
        entry = entry.astype(np.uint32)
    return FramePlan(
        q, width, plan.shots, blocks, cells, counts, guide, np.concatenate([[0], np.cumsum(np.concatenate(row_sizes))]).astype(np.int64),
        entry, choice, choices, np.asarray(plan.choices, np.uint64), plan.pairs, fill_blocks.astype(np.int64), fill_rows,
        n_rows + len(fills) if constants else -1, plan.fill_width, detectors)


class FrameTiles(EventTiles):
    """The tiles of a `FramePlan`."""

    _FIRST_EVENTS = "sdim_frame_events"
    _MODULE = "frames"

    def __init__(self, plan: FramePlan, key: tuple, gpu: _gpu.Device | None = None):
        super().__init__(plan, key, rules.FRAME_STREAM, gpu)
        if self.empty:
            return
        with self.gpu.current():
            self._kernels |= {name: self.gpu.kernel("frames", name) for name in ("sdim_frame_fills", "sdim_frame_constants")}
            self._fills = copy.copy(self._args)
            self._fills.blocks, self._fills.number = map(self._memory.copy_of, (plan.fill_blocks, plan.fill_rows))
            self._fills.first_block, self._fills.per_word = len(plan.blocks), plan.fill_words
            self._constants = copy.copy(self._args)
            self._constants.first_block = max(0, plan.constants)

    def _draws(self) -> bool:
        return len(self.plan.blocks) + len(self.plan.fill_blocks) > 0 or self.plan.constants >= 0

    def _draw(self, piece, first: int, tiles: int, rows: int | None = None) -> None:
        super()._draw(piece, first, tiles, rows)
        for name, args, items in (("sdim_frame_fills", self._fills, len(self.plan.fill_blocks) * rules.LANES),
                                  ("sdim_frame_constants", self._constants, self.plan.shots if self.plan.constants >= 0 else 0)):
            args = copy.copy(args)
            args.rows = piece.rows if rows is None else rows
            args.first_tile, args.tiles, args.items = first, tiles, items * tiles
            _gpu.launch(self.gpu, self._kernels[name], args, piece.stream)


class GpuFrameStream(GpuStream):
    """The shots of a circuit and a seed: the detectors and observables that `ForwardShots` gives, in the same order."""

    def __init__(self, circuits: list, n: int, q: int, seed, gpu: _gpu.Device | None = None, plan: FramePlan | None = None):
        plan = frame_plan(circuits, n, q) if plan is None else plan
        super().__init__(FrameTiles(plan, _stream_key(seed), gpu), (plan.detectors, plan.width - plan.detectors))
