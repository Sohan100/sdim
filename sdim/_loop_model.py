"""
What a study needs of the error model of a circuit with a long loop without writing out its rounds: the text of the model for a
hash, and its shots as sparse rows. Internal, for `shepherd`. native/core-error-model.md says why the passes give the same lines.
"""
from __future__ import annotations

import json
from collections.abc import Iterator

import numpy as np

from . import _backend
from ._dem_event_sampler import _EventRows, _native_key, _rows_of
from ._locks import CopiedLock, alone_under_lock
from ._model_store import ModelStore
from ._poisson_plan import DEM_STREAM, MAX_PAIRS, MOST_TILE_SHOTS, row_bytes
from ._poisson_rows import native_rows
from .dem import _held_arrays, _held_mechanisms

# The pieces of the text have at least so many bytes.
_PIECE = 1 << 20
# The labels of so many detectors are written at a time.
_LABELS = 1 << 14


def _same_until(a: list, b: list) -> int:
    """The number of entries at the start of two lists that are the same."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _in_json(text: str) -> bytes:
    """The text as it stands inside a JSON string."""
    return json.dumps(text)[1:-1].encode()


def _label_pieces(few, more, passes: int) -> Iterator[bytes] | None:
    """The DETECTOR lines of a model with `passes` more passes than `few`, or None if the labels do not go on like that."""
    a, b = [[str(label) if label else "" for label in model.detector_labels] for model in (few, more)]
    if not any(b):
        return iter(())
    first, step = _same_until(a, b), len(b) - len(a)
    period = b[first:first + step]
    if b[first + step:] != a[first:]:
        return None

    def pieces():
        at = 0
        for labels, times in ((a[:first], 1), (period * (_LABELS // max(1, step) + 1), None), (a[first:], 1)):
            left = passes * step if times is None else len(labels)
            while left:
                now = labels[:left]
                yield _in_json("".join(f"DETECTOR D{i} {json.dumps(label)}\n" for i, label in enumerate(now, at) if label))
                at += len(now)
                left -= len(now)
    return pieces()


def text_pieces(folded, block: int, short: int) -> Iterator[bytes] | None:
    """
    `str(folded.unroll())` as it stands inside a JSON string, in pieces, or None where the lines don't go on from pass to pass.

    Args:
        folded: A `FoldedErrorModel`.
        block: The block whose passes are not written out. The others are.
        short: The passes to compare with those of one more: at least 2 w + 2, with w the number that `folded.spans` has for
            the block. Below it the text could be wrong.
    """
    native = getattr(_backend._native(), "LoopText", None)
    passes = folded.blocks[block][0]
    if native is None or not short < passes:
        return None
    models = [folded.with_passes(block, k) for k in (short, short + 1)]
    if None in models:
        return None
    few, more = models
    step, left = more.num_detectors - few.num_detectors, passes - short
    labels = _label_pieces(few, more, left)
    if labels is None:
        return None
    heads, lines = [], []
    for model in models:
        model.detector_labels = [""] * model.num_detectors      # they are in `labels`
        text = str(model)
        at = text.find("\nERROR") + 1 or len(text)
        heads.append(text[:at].split("\n"))
        lines.append(text[at:])
    if heads[0][:1] + heads[0][2:] != heads[1][:1] + heads[1][2:] or not all(text.isascii() for text in lines):
        return None
    pieces = native(*lines, step, left)
    if not pieces.fits:
        return None
    head = heads[0]
    head[1] = f"DETECTORS {few.num_detectors + left * step}"

    def text():
        yield _in_json("\n".join(head[:3]) + "\n")
        yield from labels
        yield _in_json("\n".join(head[3:]))
        while piece := pieces.next(_PIECE):
            yield piece
    return text()


def _within(model, written: int, first: int, last: int, detectors: int) -> bool:
    """Whether the lines have detectors below `detectors` in every pass, whose shifts are `first` to `last`. native.loop_rows needs it."""
    held = _held_arrays(model)
    targets = held.target if isinstance(held, ModelStore) else np.array([t for m in held for g in m.generators for t in g], dtype=np.int64)
    found = targets[targets < written]
    return not found.size or min(first, last) + int(found.min()) >= 0 and max(first, last) + int(found.max()) < detectors


def _long_tiles(model, seed):
    """
    `_rows_of` with the longest tiles, or None for a model with tables. A shot of the stream is one pass, which has few events, and
    a tile costs something even without one. A batch took 2 to 14 % less than with tiles of 1,024 shots.
    """
    key = _native_key(seed)
    made = None if key is None else native_rows(model, *key, DEM_STREAM, tile=MOST_TILE_SHOTS)
    return None if made is None else _EventRows(model, seed, made=(key, made))


class LoopSampler:
    """
    Shots of a `FoldedErrorModel` with the law of `folded.unroll()`, as sparse rows. A pass of lines is drawn for each pass of each
    shot, and only those with an event are read, so nothing here grows with the number of passes but the rows. They are not the rows that a sampler of the
    written-out model gives for the seed.
    """

    @classmethod
    def of(cls, folded, seed=None) -> LoopSampler | None:
        """The sampler, or None for a model that the event sampler does not take section by section."""
        native = getattr(_backend._native(), "loop_rows", None)
        found = None if native is None else folded._sections()
        if found is None:
            return None
        self = cls.__new__(cls)
        self.num_detectors, self.num_observables, written, blocks, sections = found
        self.dimension = folded.dimension
        self.row_bytes = row_bytes(self.num_detectors + self.num_observables, self.dimension)
        self._native, self._isa, self._lock = native, _backend.native_isa(), CopiedLock()
        self._sections, self._tiles, self._blocks = [], [], 1
        self.events = 0.0           # the mean number of events of a shot
        seeds = np.random.SeedSequence(seed).spawn(len(sections))
        for i, ((shift, model), key) in enumerate(zip(sections, seeds)):
            passes, step = blocks[i // 2] if i % 2 else (1, 0)
            if not passes or not len(_held_mechanisms(model)):
                continue
            rows = _long_tiles(model, key) or _rows_of(model, key)
            if rows is None or rows._rows is None or not _within(model, written, shift, shift + (passes - 1) * step,
                                                                 self.num_detectors):
                return None
            self.events += passes * rows._rows.events
            self._sections.append((rows._rows, passes, shift, step, written))
            self._tiles.append(rows.plan.shots)
            self._blocks = max(self._blocks, rows._rows.blocks)
        self._next = [0] * len(self._sections)
        return self

    def places(self, sizes: list[int]) -> list[tuple]:
        """The next shots of the stream, sizes[i] of them in place i. `rows` draws those of a place, on any thread."""
        return alone_under_lock(self._lock, self._places, sizes)

    def _places(self, sizes: list[int]) -> list[tuple]:
        found, first = [], self._next
        for shots in sizes:
            # Whole tiles, so that no two places have one in common.
            past = [at + -(-passes * shots // tile) * tile
                    for at, (_, passes, *_), tile in zip(first, self._sections, self._tiles)]
            if max(past, default=0) * self._blocks > MAX_PAIRS:
                raise ValueError("the stream of this seed has no more shots")
            found.append((shots, first))
            first = past
        self._next = first
        return found

    def rows(self, place: tuple) -> tuple:
        """
        (offsets, detectors, values, observables) of the shots of a place, in int64: the fired detectors of shot s and their
        values at offsets[s] .. offsets[s + 1] - 1, and a row of observables for each shot.
        """
        shots, first = place
        if shots <= 0 or not self._sections:
            shots, nothing = max(shots, 0), np.zeros(0, dtype=np.int64)
            return np.zeros(shots + 1, dtype=np.int64), nothing, nothing, np.zeros((shots, self.num_observables), dtype=np.int64)
        parts = [(rows, at, *rest) for (rows, *rest), at in zip(self._sections, first)]
        offsets, detectors, values, obs = self._native(parts, shots, self.num_detectors, self.num_observables, self._isa)
        return offsets, detectors, values, obs.reshape(shots, self.num_observables)

    def sample_sparse(self, shots: int) -> tuple:
        """`rows` of the next `shots` shots."""
        return self.rows(self.places([shots])[0])
