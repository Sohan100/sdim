"""
The frame sampler of circuits on a GPU, with the bytes of `ForwardShots`. Internal: nothing in sdim calls it yet.

`frame_plan` writes what the table of a `ForwardPlan` says as the arrays of an `EventPlan`. A noise gate is a source whose
rows are what the X and the Z of its qudits reach. So the kernels for error models draw most of a circuit, and those of
native/src/gpu/frames.cpp the rest: first events with uniform Paulis and stars, fills and constants.
"""

import copy
from typing import NamedTuple

import numpy as np

from . import _gpu_folds as folds
from . import _frame_forward as forward
from . import _backend, _gpu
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

    `with_rounds` keeps one round of the sources that come again. Row k of `parts` is (first source, its number among those that
    are kept, sources of a round, step of the columns), and row b of `block_parts` has the first of them for block b and the last
    one + 1. An entry then has twice its column, plus 1 if the column moves with the round.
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
    parts: np.ndarray | None = None
    block_parts: np.ndarray | None = None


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
        at = folds.ranges(set_ends[which], sizes)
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
            masks[source, folds.ranges(np.zeros(count, np.int64), each)] = made - np.uint64(1) | np.uint64(1) << bit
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


def with_columns(plan: FramePlan, columns: np.ndarray, width: int) -> FramePlan:
    """The plan with column k at columns[k] of `width` ones."""
    entry, own = plan.entry.astype(np.uint64), columns.astype(np.uint64)
    if plan.dimension == 2:
        # An entry that only fills up a source has column 0 and no mask.
        mask, column = entry & np.uint64((1 << MASK_BITS) - 1), entry >> np.uint64(MASK_BITS)
        entry[mask != 0] = own[column[mask != 0].astype(np.int64)] << np.uint64(MASK_BITS) | mask[mask != 0]
        entry = entry.astype(np.uint32 if width < 1 << 32 - MASK_BITS else np.uint64)
    else:
        low = np.uint64(0xFFFFFFFF)
        entry = entry & ~low | own[(entry & low).astype(np.int64)]
    return plan._replace(entry=entry, width=width)


def _numbers(values) -> np.ndarray:
    """Equal numbers from 0 on for equal values."""
    return np.unique(values, axis=0, return_inverse=True)[1].reshape(-1)


def with_rounds(plan: FramePlan) -> FramePlan:
    """The plan with the sources of repeated rounds kept once. It has to be one without fills and constants."""
    if plan.fill_rows.any() or plan.constants >= 0:
        raise ValueError("only a plan without fills and constants can keep its rounds once")
    q, blocks = plan.dimension, plan.blocks.copy()
    entry = plan.entry.astype(np.uint64)
    low = np.uint64(MASK_BITS if q == 2 else 32)
    column = (entry >> low if q == 2 else entry & np.uint64(0xFFFFFFFF)).astype(np.int64)
    factor = entry & np.uint64((1 << MASK_BITS) - 1) if q == 2 else entry >> low
    moving = np.zeros(len(entry), bool)
    table, sizes_kept, kept_entries, choice = [], [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    n_rows = n_entries = n_sources = 0
    # Neighbours of one form are folded as one, since a block can end in the middle of a round.
    forms = [tuple(block[[B_RANK, B_WIDTH, B_KIND, B_EVERY]]) for block in blocks]
    firsts, lasts = blocks[:, B_FIRST], blocks[:, B_FIRST] + (blocks[:, B_MANY] & 0xFFFFFFFF)
    b = 0
    while b < len(blocks):
        end = b + 1
        while end < len(blocks) and forms[end] == forms[b] and firsts[end] == lasts[end - 1]:
            end += 1
        first, last = int(firsts[b]), int(lasts[end - 1])
        count, rank, wide = last - first, int(blocks[b, B_RANK]), int(blocks[b, B_WIDTH])
        kinds = plan.choice[first:last]
        if blocks[b, B_KIND] != ONCE:        # only first events look at their kind
            kinds = np.zeros_like(kinds)
        if wide:
            starts = (blocks[b:end, B_ENTRY] - (blocks[b:end, B_FIRST] - first) * wide).tolist()
            places = starts[0] + np.arange(count * wide)
            terms = places[factor[places] != 0]
            sizes, label = np.bincount((terms - starts[0]) // wide, minlength=count), kinds
        else:
            starts = (blocks[b:end, B_ROW] - (blocks[b:end, B_FIRST] - first) * rank).tolist()
            ends = plan.entries[starts[0]:starts[0] + count * rank + 1]
            row_sizes = np.diff(ends).reshape(count, rank)
            places = terms = np.arange(ends[0], ends[-1])
            sizes, label = row_sizes.sum(axis=1), _numbers(np.concatenate([kinds[:, None], row_sizes], axis=1))
        if len(set(starts)) != 1:
            raise AssertionError("the sources of two blocks are not next to each other")
        parts, moving[terms] = folds.fold(sizes, _numbers(label), column[terms], factor[terms])
        which = folds.kept(parts)
        choice.append(kinds[which])
        if wide:
            blocks[b:end, B_ENTRY] = n_entries - n_sources * wide
            sizes_kept.append(np.array([len(which) * wide]))
            kept_entries.append(places.reshape(count, wide)[which].reshape(-1))
        else:
            blocks[b:end, B_ROW] = n_rows - n_sources * rank
            sizes_kept.append(row_sizes[which].reshape(-1))
            kept_entries.append(ends[0] + folds.ranges((np.cumsum(sizes) - sizes)[which], sizes[which]))
        for p in parts:
            table.append((first + p.first, n_sources, p.last - p.first, p.step))
            n_sources += p.last - p.first
        n_rows += len(sizes_kept[-1])
        n_entries += len(kept_entries[-1])
        b = end
    if n_sources == len(plan.choice):
        return plan
    table = np.array(sorted(table), np.int64).reshape(-1, 4)
    block_parts = np.stack([np.searchsorted(table[:, 0], firsts, side="right") - 1, np.searchsorted(table[:, 0], lasts)],
                           axis=1).astype(np.int64)
    column = (2 * column + moving).astype(np.uint64)
    entry = column << low | factor if q == 2 else factor << low | column
    if q == 2 and 2 * plan.width < 1 << 32 - MASK_BITS:
        entry = entry.astype(np.uint32)
    return plan._replace(
        blocks=blocks, entries=np.concatenate([[0], np.cumsum(np.concatenate(sizes_kept))]).astype(np.int64),
        entry=entry[np.concatenate(kept_entries)], choice=np.concatenate(choice), fill_rows=plan.fill_rows[:0],
        parts=table, block_parts=block_parts)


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

    def _write(self, rows, det, obs, bit_packed: bool, around: bool) -> None:
        # Detector-only packed frames need no split. Copy out of the reusable
        # pinned buffer, masking padding in one vectorized pass for short rows.
        if bit_packed and not around and self.tiles.plan.dimension == 2 and not self.columns[1]:
            width, stride = int(self.columns[0]), rows.shape[1]
            if stride == (width + 7) // 8 and (width % 8 == 0 or stride in (1, 2, 4, 8)):
                # Keep the original writer's first-use check of SDIM_NATIVE_ISA.
                if _backend._native() is not None:
                    _backend.native_isa()
                if width % 8:
                    word = np.dtype(f"<u{stride}")
                    np.bitwise_and(rows.view(word), word.type((1 << width) - 1), out=det.view(word))
                else:
                    det[...] = rows
                return
        super()._write(rows, det, obs, bit_packed, around)
