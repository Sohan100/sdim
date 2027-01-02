"""
A detector error model held as flat arrays, before anyone reads its list of mechanisms.

`DetectorErrorModel.from_circuit` and the methods that make a model of lines put a `ModelStore` in the
model's __dict__ in place of the list. `DetectorErrorModel.mechanisms` makes the list when it is first
read, and from then on the list is the model. A store never changes, so its arrays are read-only.

The store of a circuit with loops holds the walk that kept them (native/core-error-model.md) and writes its
arrays when one of them is first read.
"""
from __future__ import annotations

import numpy as np

from . import _backend
from ._gc import while_paused


# Fewer mechanisms than this are made without pausing the garbage collector, which costs more than it saves.
_FEW = 400


class ModelSources:
    """
    The sources of the mechanisms of a ModelStore, whose texts are made with the list.

    Text k joins the gates first[k] .. first[k + 1] - 1 with "+". A gate is four numbers of rows: an
    index into names, the gate's row in the circuit's IR, its qudit and its second qudit. names[j] is
    "N1[...]@" or "N2[...]@", and the second qudit is part of the text for N2 only. Without names
    (None), as `DetectorErrorModel.read_from_file` makes them, rows holds uint8 numbers instead and text k
    is the UTF-8 bytes first[k] .. first[k + 1] - 1 of it, which have no line break.

    Mechanism i has text i, or, with picks, the texts pick[pick_first[i]] .. pick[pick_first[i + 1] - 1]
    joined with "+". Mechanisms with the same picks share one str within each run of `share` mechanisms
    (0 for none, as `sdim.dem._merge_groups` makes them), and those of one text always share it.
    """

    __slots__ = ("first", "rows", "names", "pick_first", "pick", "share")

    def __init__(self, first, rows, names, pick_first=None, pick=None, share: int = 0):
        _read_only(first, rows, *(() if pick is None else (pick_first, pick)))
        self.first = first
        self.rows = rows
        self.names = names
        self.pick_first = pick_first
        self.pick = pick
        self.share = share

    def picked(self, pick_first, pick, share: int = 0) -> ModelSources:
        """The sources of a model whose mechanism i joins those of the mechanisms pick[pick_first[i]] .. of this one."""
        if self.pick is not None:
            # The texts under the picks of each mechanism picked.
            start = self.pick_first[pick]
            sizes = self.pick_first[pick + 1] - start
            ends = np.zeros(len(pick) + 1, dtype=np.int64)
            np.cumsum(sizes, out=ends[1:])
            pick = self.pick[np.repeat(start - ends[:-1], sizes) + np.arange(ends[-1], dtype=np.int64)]
            pick_first = ends[pick_first]
            share = share or self.share
        return ModelSources(self.first, self.rows, self.names, pick_first, pick, share)


class FoldedLines:
    """
    The arrays of a ModelStore that are not written out yet. `walk` is the walk of sdim._native over a circuit,
    which never changes, and `objects` the labels of its params. Several stores can share one, and the arrays with it.
    """

    __slots__ = ("walk", "objects", "names", "merge", "made")

    def __init__(self, walk, objects: list, names: list, merge: bool):
        self.walk = walk
        self.objects = objects
        self.names = names
        self.merge = merge
        self.made = {}

    def columns(self) -> tuple:
        """
        The arguments of ModelStore. Threads that ask at the same time get the same arrays, as in
        `ModelStore.materialize`. An exception on the way leaves the walk here for the next call.
        """
        walk = self.walk        # read first: it is dropped only once the arrays are kept
        made = self.made.get("columns")
        if made is None:
            out = walk.columns(self.objects, self.names, self.merge, -1, 0)
            if out is None:
                raise RuntimeError("the lines of this model could not be written out")
            *arrays, source_first, source_rows, names = out[4]
            _read_only(*arrays)
            made = self.made.setdefault("columns", (*arrays, ModelSources(source_first, source_rows, names)))
        self.walk = None
        return made


class ModelStore:
    """
    The mechanisms of a model.

    Mechanism i has probability[i] and the generators first[i] .. first[i + 1] - 1. Generator g has
    the entries offset[g] .. offset[g + 1] - 1 of target and coefficient, in the order of its dict.
    No mechanism has a table, except in a TableStore.

    The first six have no value in a store of `folded` until one of them is read.
    """

    __slots__ = ("probability", "first", "offset", "target", "coefficient", "sources", "made", "_ranges", "lines")

    def __init__(self, probability, first, offset, target, coefficient, sources: ModelSources):
        _read_only(probability, first, offset, target, coefficient)
        self._fill(probability, first, offset, target, coefficient, sources)
        self.made = {}
        self._ranges = None
        self.lines = None

    def _fill(self, probability, first, offset, target, coefficient, sources) -> None:
        self.probability = probability
        self.first = first
        self.offset = offset
        self.target = target
        self.coefficient = coefficient
        self.sources = sources

    @classmethod
    def folded(cls, lines: FoldedLines) -> ModelStore:
        """The store of `lines`, which are written out when an array is first read."""
        store = cls.__new__(cls)
        store.made = {}
        store._ranges = None
        store.lines = lines
        return store

    def __getattr__(self, name: str):
        # Python asks here only for what has no value. Each array stays unset until it is right, so a reader that
        # was stopped in the middle, or that meets another thread, comes here again and gets the same arrays.
        if name not in _FOLDED_FIELDS:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        lines = self.lines
        if lines is not None:
            self._fill(*lines.columns())
            self.lines = None
        return object.__getattribute__(self, name)

    @classmethod
    def built(cls, probability, first, offset, target, coefficient, source_first, source_rows, names) -> ModelStore:
        """The store of what sdim._native's dem_mechanisms and, without tables, dem_from_blocks return."""
        return cls(probability, first, offset, target, coefficient, ModelSources(source_first, source_rows, names))

    @classmethod
    def read(cls, probability, first, offset, target, coefficient, source_first, source_text) -> ModelStore:
        """The store of what sdim._native's read_dem returns."""
        return cls(probability, first, offset, target, coefficient, ModelSources(source_first, source_text, None))

    @classmethod
    def copied(cls, columns: tuple) -> ModelStore:
        """The store of the arrays of sdim._native's unpacked_columns. Its mechanisms have an empty source."""
        first = np.zeros(len(columns[0]) + 1, dtype=np.int64)
        return cls(*columns, ModelSources(first, np.zeros(0, dtype=np.uint8), None))

    def __len__(self) -> int:
        return len(self.probability)

    def columns(self) -> tuple:
        """The arrays that sdim._native's sampler set-up reads."""
        return self.probability, self.first, self.offset, self.target, self.coefficient

    def materialize(self, fields: dict, cls: type) -> list:
        """
        Puts the list of mechanisms, instances of `cls`, in fields["mechanisms"] (a model's __dict__), in
        place of this store, and returns it. Threads that read it at the same time get one list: each
        may make one, and dict.setdefault, which is atomic, picks it. So there is no lock for a fork
        to leave held.
        """
        made = self.made.get("list")
        if made is None:
            if len(self.probability) < _FEW:
                made = self._list(cls)
            else:
                made = while_paused(self._list, cls)
            made = self.made.setdefault("list", made)
        # In one step: another thread can assign `mechanisms`, and its list stays.
        from . import _native
        _native.replace_held(fields, "mechanisms", self, made)
        return made

    def num_tabled(self) -> int:
        """How many mechanisms have a table."""
        return 0

    def with_targets(self, target: np.ndarray) -> ModelStore:
        """This model with other targets."""
        return ModelStore(self.probability, self.first, self.offset, target, self.coefficient, self.sources)

    def copy(self) -> ModelStore:
        """A store on the same arrays that makes a list of its own."""
        return ModelStore(*self.columns(), self.sources)

    def text(self, num_detectors: int) -> str | None:
        """The ERROR lines of `str` of the model, each ending in a line break."""
        sources = self.sources
        return _backend._native().dem_text_columns(
            *self.columns(), num_detectors, sources.first, sources.rows, sources.names, sources.pick_first,
            sources.pick)

    def _list(self, cls: type) -> list:
        sources = self.sources
        # The extension that made this store, also where `_backend._native` is told to give none.
        from . import _native
        return _native.model_mechanisms(
            cls, self.probability, self.first, self.offset, self.target, self.coefficient,
            sources.first, sources.rows, sources.names, sources.pick_first, sources.pick, sources.share)

    def merged(self, d: int) -> ModelStore | None:
        """The store of `DetectorErrorModel.merge_lines` at dimension q (`d`), or None where it needs the list."""
        native = _backend._native()
        out = None if native is None else native.model_merge_lines(d, *self.columns())
        if out is None:
            return None
        *columns, pick_first, pick = out
        return ModelStore(*columns, self.sources.picked(pick_first, pick))

    def flat(self) -> tuple:
        """
        (n_gens, sizes, targets, coefficients) as `sdim.dem._flat_generators` gives them: arrays of the
        caller's own, since it reduces them in place and numba compiles a kernel anew for read-only ones.
        """
        return np.diff(self.first), np.diff(self.offset), self.target.copy(), self.coefficient.copy()

    def ranges(self) -> tuple:
        """The largest target, and the smallest and largest coefficient (-1, 0 and 0 without entries)."""
        found = self._ranges
        if found is None:
            if len(self.target):
                found = int(self.target.max()), int(self.coefficient.min()), int(self.coefficient.max())
            else:
                found = -1, 0, 0
            self._ranges = found
        return found


class PauliTables:
    """
    The tables of a TableStore. Table t has the rows first[t] .. first[t + 1] - 1, each with its probability and width[t]
    coefficients (2 for one qudit, 4 for two), which follow one another in `coefficient`.

    The `sdim.dem.PauliTable` objects are made when somebody asks for the list of mechanisms.
    """

    __slots__ = ("width", "first", "coefficient", "probability", "made")

    def __init__(self, width, first, coefficient, probability, made: list | None = None):
        _read_only(width, first, coefficient, probability)
        self.width = width
        self.first = first
        self.coefficient = coefficient
        self.probability = probability
        self.made = {} if made is None else {"list": made}

    @classmethod
    def of(cls, tables: list) -> PauliTables:
        """The arrays of a list of PauliTable objects, which it keeps. None of them holds `*`."""
        first = np.zeros(len(tables) + 1, dtype=np.int64)
        np.cumsum([len(table.probabilities) for table in tables], out=first[1:])
        none = np.zeros(0, dtype=np.int64)
        return cls(np.array([table.num_coords for table in tables], dtype=np.int64), first,
                   np.concatenate([none, *(table.coefficients.reshape(-1) for table in tables)]),
                   np.concatenate([none.astype(np.float64), *(table.probabilities for table in tables)]), tables)

    def objects(self) -> list:
        """The PauliTable objects, the same ones for every caller (see `ModelStore.materialize`)."""
        made = self.made.get("list")
        if made is None:
            from .dem import PauliTable
            width, first = self.width.tolist(), self.first.tolist()
            made, at = [], 0
            for t, each in enumerate(width):
                rows = first[t + 1] - first[t]
                made.append(PauliTable(each, self.coefficient[at:at + rows * each].reshape(rows, each),
                                       self.probability[first[t]:first[t + 1]]))
                at += rows * each
            made = self.made.setdefault("list", made)
        return made


class TableStore(ModelStore):
    """
    The mechanisms of a model in which some have a table. Mechanism i has the table table[i] of `tables`, or none for -1. One
    with a table has a generator for each coordinate of it, the empty ones included, and the table's total as probability.

    The tables have passed `PauliTable.check` at the dimension q. It is a class of its own so that code which asks for a
    ModelStore, and so for a model without tables, reads the list of mechanisms instead.
    """

    __slots__ = ("table", "tables", "q")

    def __init__(self, probability, first, offset, target, coefficient, sources: ModelSources, table, tables: PauliTables,
                 q: int):
        super().__init__(probability, first, offset, target, coefficient, sources)
        _read_only(table)
        self.table = table
        self.tables = tables
        self.q = q

    def _list(self, cls: type) -> list:
        made = super()._list(cls)
        tables = self.tables.objects()
        at = np.flatnonzero(self.table >= 0)
        for i, t in zip(at.tolist(), self.table[at].tolist()):
            made[i].table = tables[t]
        return made

    def line_columns(self, d: int, limit: int = -1) -> tuple | None:
        """
        (columns, mechanism) of the model at the prime dimension q (`d`) with the first-order lines of `sdim.dem._table_lines` in
        place of each mechanism that has a table: the arrays of a ModelStore, and the mechanism of this store that each of its
        mechanisms comes from. None where sdim._native does not make them, which is also so if the tables are not known to
        fit this dimension and if a table gives more than `limit` lines (-1 for no limit).
        """
        native = _backend._native()
        if native is None or d != self.q:
            return None
        tables = self.tables
        return native.table_lines(self.columns(), self.table, tables.width, tables.first, tables.coefficient,
                                  tables.probability, d, limit)

    def table_arrays(self) -> tuple:
        """The table of each mechanism and the arrays of the tables, as sdim._native's TableArrays reads them."""
        tables = self.tables
        return self.table, tables.width, tables.first, tables.coefficient, tables.probability

    def alias_arrays(self) -> tuple | None:
        """What `DetectorErrorModel._table_arrays` returns, or None where sdim._native does not make it."""
        native = _backend._native()
        tables = self.tables
        rows = np.diff(tables.first)
        made = None if native is None or rows.max(initial=0) >= 1 << 32 else native.alias_tables(tables.first, tables.probability)
        if made is None:
            return None
        info = np.zeros((len(rows), 5), dtype=np.int64)
        info[:, 0] = tables.first[:-1]
        info[:, 1] = rows
        info[1:, 2] = np.cumsum(rows * tables.width)[:-1]
        info[:, 3] = tables.width
        info[:, 4] = (1 << 32) % np.maximum(rows, 1)
        return self.table.copy(), info, *made, tables.coefficient.astype(np.uint64)

    def num_tabled(self) -> int:
        return int(np.count_nonzero(self.table >= 0))

    def with_targets(self, target: np.ndarray) -> TableStore:
        return TableStore(self.probability, self.first, self.offset, target, self.coefficient, self.sources, self.table,
                          self.tables, self.q)

    def copy(self) -> TableStore:
        return self.with_targets(self.target)

    def merged(self, d: int) -> TableStore | None:
        native = _backend._native()
        out = None if native is None else native.model_merge_lines(d, *self.columns())
        if out is None:
            return None
        # A mechanism with a table has two generators or more, so it is none of those that are merged.
        *columns, pick_first, pick = out
        return TableStore(*columns, self.sources.picked(pick_first, pick), self.table[pick[pick_first[:-1]]], self.tables,
                          self.q)


def built_store(columns: tuple, q: int) -> ModelStore:
    """The store of what sdim._native's dem_from_blocks returns, a TableStore if a mechanism has a table."""
    if len(columns) == 8:
        return ModelStore.built(*columns)
    *arrays, source_first, source_rows, names, (table, tables) = columns
    return TableStore(*arrays, ModelSources(source_first, source_rows, names), table, PauliTables(*tables), q)


_FOLDED_FIELDS = frozenset(("probability", "first", "offset", "target", "coefficient", "sources"))


def _read_only(*arrays) -> None:
    for array in arrays:
        array.setflags(False)           # its first argument is `write`; by name it takes twice as long
