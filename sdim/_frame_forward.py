"""
The forward frame sampler: detector samples of a circuit from the draws of `docs/design/frame-events.md`, gate by gate.

`plan_of` reads the circuits once and looks at nothing backwards, so the first shot is ready at once. The native class
FrameForward (native/src/frame_forward.cpp) reads the arrays of a circuit and runs the shots. Python reads what it leaves,
which is loops, unusual rows and several circuits. Without the extension `sdim._frame_forward_kernel` runs the shots, and
gives the same rows.
"""

from __future__ import annotations

import copy
import operator
import random
import sys
import re
import threading
from functools import lru_cache, partial
from itertools import groupby
from math import gcd
from typing import NamedTuple

import numpy as np

from . import _backend, _streams
from ._arrays import same_array
from . import _circuit_object
from ._circuit_object import circuit_core as _circuit_core
from . import _frame_draws as rules
from . import _poisson_plan as events
from ._locks import alone_under_lock, under_lock
from ._poisson_rates import RATE_BITS, _choice_lists, neg_log_ratio, subgroup_rate
from ._random import draw_seed
from ._sampling import _check_bit_packed, _sample_dtype
from ._signals import raised_by_signal_handler
from .circuit import Circuit, _OperationStore, _ROW, operations_of
from .gatedata import IDENTITY_ERROR_IDS, SKIPPED_ANNOTATION_IDS, _held_params
from .tableau.tableau_composite import PendingWeyl, WeylTableau
from .tableau.tableau_prime import PendingIdentity
from ._primes import isprime
from ._observable_sums import refuse

_N2 = 18
_MUL = 22
_DETECTOR, _OBSERVABLE = 19, 20
# I, TICK and the annotations that every simulator skips.
_SKIPPED = (0, 21, *SKIPPED_ANNOTATION_IDS, *IDENTITY_ERROR_IDS)
_ROWS_BYTES = 1 << 18         # the rows that get their constants together
_CONSTANT_SHOTS = 4096        # and the shots that are drawn before that
# A run of raw records takes fewer shots together when they have more events than this.
_MOST_EVENTS = 1 << 22
_ONE = 1 << RATE_BITS      # the rate 1
_NO_CELLS, _NO_CHOICES = np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int64)
# From this many shots on, at q = 2 and above, the table of ForwardPlan.make_table pays for itself. Its size is at most
# _TABLE_SIZE and 32 for each gate, and that of its fills one for _GATES_PER_FILL gates. Its sets have at most
# _MEAN_PLACES places on average, or at q = 2 they are rows of at most _ROW_WORDS words. The extension finds the limit on
# places from q, the noise and the gates.
_TABLE_SHOTS = 256, 64
_TABLE_SIZE = 1 << 22
_GATES_PER_FILL = 16
_MEAN_PLACES = 16
_ROW_WORDS = 64
# A thread is worth it for this many ns of work. The other times are in ns too, at q = 2 and above: an event and a value of
# the output with the table, and a record or a column for 64 shots with the run through the gates.
_THREAD_NS = 1_000_000
_SMALL_BYTES = 1 << 20       # see is_small
_EVENT_NS = 17, 60
_VALUE_NS = 0.1, 0.5
_ROW_NS = 14, 150


def _work_ns(count: int, large: bool, records: int, columns: int, events: float, from_table: bool) -> float:
    """About the time of `count` shots on one thread in ns. `large` says that q > 2, and `events` are those of a shot."""
    rows = count * columns * _VALUE_NS[large] if from_table else count / 64 * (records + columns) * _ROW_NS[large]
    return count * events * _EVENT_NS[large] + rows


def ask_for_threads(shots: int, size: int, work) -> None:
    """
    ThreadsNotLoaded for a call that will share its shots among threads, in parts of `size`, while the module for that isn't loaded.
    `work()` is the time of the call on one thread in ns. For a caller that holds locks, before it draws anything.
    """
    if shots > size and "sdim._tasks" not in sys.modules and work() >= 2 * _THREAD_NS:
        from ._lazy_jit import thread_count

        if thread_count() > 1:
            raise _circuit_object.ThreadsNotLoaded


class _Unusual(Exception):
    """The circuit has something that the forward sampler leaves to the other one."""


class Kind(NamedTuple):
    """
    What the noise gates with one gate name and one set of parameters draw, by rule 1 of the note.

    Attributes:
        form (int): One of the forms of `sdim._frame_draws`.
        rate (int or None): The rate in units of 2**-RATE_BITS, None for one event in every shot.
        rank (int): The coefficients of a uniform Pauli, 0 for a table.
        phase (bool): Whether a uniform Pauli of rank 1 is a power of Z.
        stars (bool): Whether the non-zero exponents of a table are drawn.
        rows (tuple): The exponents (x1, z1, x2, z2) of the rows of a table.
        weights (tuple): Their integer weights.
    """

    form: int
    rate: int | None
    rank: int = 0
    phase: bool = False
    stars: bool = False
    rows: tuple = ()
    weights: tuple = ()


def _first_rate(n: int, d: int) -> int | None:
    """The rate of first events of probability n / d, None for a probability of 1 or more."""
    if n >= d:
        return None
    common = gcd(n, d)
    return neg_log_ratio((d - n) // common, d // common)


@lru_cache(maxsize=4096)
def _uniform_kind(channel: str, p: float, q: int) -> Kind | None:
    forms = {"f": (rules.FLIP, 1), "p": (rules.PHASE, 1), "d": (rules.ONE, 2), "2": (rules.TWO, 4)}
    if channel not in forms:
        raise _Unusual
    form, rank = forms[channel]
    if p <= 0:
        return None
    # min(p, 2) / (1 - q**-rank) in integers, without `fractions`, which a first shot need not load.
    n, d = (min(p, 2.0) if p == p else 2.0).as_integer_ratio()
    count = q ** rank
    pi = n * count / (d * (count - 1))              # rounded to the nearest binary64 number
    if pi > 1:
        if p < 1:
            n, d = p.as_integer_ratio()
        return Kind(rules.FIRST + 1 + rank, neg_log_ratio(d - n, d) if p < 1 else None, rank, channel == "p")
    rate = subgroup_rate(pi)
    if rate is not None and rank == 1:
        rate = rate // 2 if q == 2 else rate * (q - 1) // q
    return None if rate == 0 else Kind(form, rate, rank, channel == "p")


@lru_cache(maxsize=4096)
def _plain_rate(channel: str, p: float, q: int):
    """
    `_uniform_kind` for FrameForward.read_plain: (form, low and high 64 bits of the rate, class, rank, phase), None for a
    gate that never fires, or False for a kind that ForwardPlan has to set up.
    """
    kind = _uniform_kind(channel, p, q)
    if kind is None:
        return None
    if kind.form >= rules.FIRST or kind.rate is None or kind.rate.bit_length() > 127:
        return False
    return (kind.form, kind.rate & (1 << 64) - 1, kind.rate >> 64, rules.rate_class(kind.rate), kind.rank, kind.phase)


def _slow_count(low: int, middle: int, high: int, word: int) -> int:
    """The number of candidates of a block with this mean for the first word of its stream."""
    table = _counts(low | middle << 64 | high << 128)
    return table.first + int(np.searchsorted(table.thresholds, np.uint64(word), side="right"))


@lru_cache(maxsize=64)
def _digits(q: int) -> tuple:
    """The coefficients of one word, and the words of a fill."""
    per_word = events.values_per_word(q)
    return per_word, 1 if q == 2 else rules.fill_words(per_word)


# The entries of a table whose kind _table_kind keeps.
_KEPT_ENTRIES = 32


def _table_kind(params: dict, two: bool, q: int) -> Kind | None:
    table = params.get("pauli_probs")
    if type(table) is dict and len(table) <= _KEPT_ENTRIES:
        # Many gates have equal tables. The contents are the key, so a table changed in place is another one.
        items = tuple(table.items())
        try:
            return _known_table(items, _table_types(items), two, q)
        except TypeError:       # an entry without a hash
            pass
    return _new_table(params, two, q)


def _types(item: tuple) -> tuple:
    """The types in an entry of a table. 1, 1.0 and True are equal, but a table may hold only some of them."""
    key, value = item
    if type(key) is not tuple and issubclass(type(key), tuple):
        # A subclass can even change how its coordinates are read. Never reuse such a table.
        raise TypeError("uncached tuple subclass")
    return type(key), tuple(map(type, key)) if type(key) is tuple else None, type(value)


def _table_types(items: tuple) -> tuple | None:
    """None when an entry equal to another such entry must have the same types throughout."""
    # A stored table has tuple keys of plain ints or strings and plain float values. Ints and
    # strings never compare equal, so its contents already distinguish every coordinate type.
    for key, value in items:
        if type(value) is not float or type(key) is not tuple:
            return tuple(map(_types, items))
        for entry in key:
            if type(entry) is not int and type(entry) is not str:
                return tuple(map(_types, items))
    return None


@lru_cache(maxsize=1024)
def _known_table(items: tuple, types: tuple | None, two: bool, q: int) -> Kind | None:
    return _new_table({"pauli_probs": dict(items)}, two, q)


def _new_table(params: dict, two: bool, q: int) -> Kind | None:
    from .pauli_channel import MixedTableError, pauli_table_sampler

    stars = False
    identity = None
    if params.get("pauli_probs") is not None:
        table = pauli_table_sampler(params["pauli_probs"], q, 1 + two)
        if table.mixed:
            raise MixedTableError("The forward frame sampler")      # left to the other sampler, which takes it
        stars = bool(table.uniform)
        rows = [tuple(row) + (0,) * (0 if two else 2) for row in table.exponents.tolist()]
        ratios = [float(p).as_integer_ratio() for p in table.probabilities]
    else:
        from .program import _prob_dist_cdf
        _prob_dist_cdf(params["prob_dist"], q)      # checks the distribution
        rows = [(i // q ** 3, i // q ** 2 % q, i // q % q, i % q) for i in range(1, q ** 4)]
        ratios = [float(p).as_integer_ratio() for p in params["prob_dist"]]
        if ratios:
            identity, ratios = ratios[0], ratios[1:]
    kept = [(row, n, d) for row, (n, d) in zip(rows, ratios, strict=True) if n]
    if not kept:
        return None
    # Each reduced binary64 denominator is a power of two. The largest is their LCM, so these are
    # exactly the same integer choice weights as for fractions, including for subnormals.
    scale = max(d for _, _, d in kept)
    weights = tuple(n * (scale // d) for _, n, d in kept)
    fired, total = sum(weights), scale
    if identity is not None:
        # prob_dist is normalized by the total of all entries. The discarded identity contributes
        # to that total only, never to the scale of the retained weights.
        n, d = identity
        fired *= d
        total = fired + n * scale
    rate = _first_rate(fired, total)
    if rate == 0:
        return None
    words = 1 + (max(sum(map(bool, row)) for row, _, _ in kept) if stars and q > 2 else 0)
    return Kind(rules.FIRST + words, rate, 0, False, stars and q > 2, tuple(row for row, _, _ in kept), weights)


def kind_of(params: dict, two: bool, q: int) -> Kind | None:
    """
    What a noise gate with these params draws, None if it never fires.

    Raises:
        ValueError: If a table is not valid.
    """
    if params.get("pauli_probs") is not None or (two and params.get("prob_dist") is not None):
        return _table_kind(params, two, q)
    channel = "2" if two else params["noise_channel"]
    if channel == "2" and not two:
        raise ValueError("N1 noise_channel must be 'd', 'f' or 'p'")
    return _uniform_kind(channel, float(params["prob"]), q)


@lru_cache(maxsize=256)
def _choice_cells(weights: tuple) -> tuple:
    bits, threshold, alias = _choice_lists(weights)
    # The frame reader takes pairs of uint64s. Fill a single array in its final layout.
    cells = np.empty(2 * len(threshold), dtype=np.uint64)
    cells[::2] = threshold
    cells[1::2] = alias
    return bits, cells


@lru_cache(maxsize=1024)
def _counts(mean: int):
    from ._poisson_tables import count_table

    return count_table(mean)


def _counter(means: list):
    """The function that gives the number of candidates of a block for the first word of its stream."""
    def count(block: int, word: int) -> int:
        table = _counts(means[block])
        return table.first + int(np.searchsorted(table.thresholds, np.uint64(word), side="right"))
    return count


# The types of parameters that nobody can change in place.
_FIXED = frozenset((int, float, str, bool, type(None)))


def _is_fixed(value) -> bool:
    """Whether the owner of this value of a param cannot change it in place."""
    if type(value) in _FIXED or isinstance(value, np.generic):
        return True
    # A Fraction is fixed too. Where `fractions` is not loaded, nobody has made one.
    return type(value) is getattr(sys.modules.get("fractions"), "Fraction", None)


def _can_change(params: dict) -> bool:
    """Whether a parameter could be changed in place, as a table or an array with one number can."""
    for value in params.values():           # called for each noise gate: no generator, and nothing made
        if type(value) not in _FIXED and not _is_fixed(value):
            return True
    return False


class _Kinds:
    """
    The kinds of a circuit, numbered as they come up. The native reader calls `store_row` for each new parameter.

    `can_change` says whether a parameter read so far could be changed in place, also one of a gate that does nothing now.
    """

    def __init__(self, q: int):
        self.q = q
        self.kinds: list = []
        self.groups: list = []          # (form, class) of each group
        self.group: dict = {}
        self.known: dict = {}
        self.of_kind: list = []         # the group of each kind
        self.can_change = False         # whether a value was read that its owner can change in place
        self.constants: list = []       # (is observable, column, constant mod q) of the columns with one that is not 0
        self.odd: list = []             # (is observable, column) of the columns that are not linear
        self.functions: list = []       # for each of them its function and the places of its records in `extra`
        self.extra: dict = {}           # the records that these functions read, with their places

    def add(self, kind: Kind | None):
        if kind is None:
            return None
        made = self.known.get(kind)
        if made is None:
            # One event in every shot comes before every rate.
            key = kind.form, float("-inf") if kind.rate is None else -rules.rate_class(kind.rate)
            group = self.group.setdefault(key, len(self.groups))
            if group == len(self.groups):
                self.groups.append(key)
            made = self.known[kind] = group, len(self.kinds)
            self.kinds.append(kind)
            self.of_kind.append(group)
        return made

    @staticmethod
    def params(head: tuple, value) -> dict:
        return _held_params(head, value)

    def store_row(self, head: tuple, value, gate: int):
        return self.noise(self.params(head, value), gate == _N2)

    def noise(self, params: dict, two: bool):
        """(group, number) of the kind of a noise gate, or None if it never fires."""
        try:
            self.note(params)       # also for noise that never fires, since that can change too
            return self.add(kind_of(params, two, self.q))
        except (ValueError, TypeError, KeyError) as error:
            raise _Unusual from error       # the other sampler refuses it with its own message

    def note(self, params: dict) -> None:
        if not self.can_change:
            self.can_change = _can_change(params)

    def store_factor(self, head: tuple, value) -> tuple:
        return self.factor(self.params(head, value))

    def fixed_factor(self, head: tuple, value) -> tuple | None:
        """`store_factor` for FrameForward.read_plain, None for a factor that could be changed in place."""
        params = self.params(head, value)
        return None if _can_change(params) else self.factor(params)

    def factor(self, params: dict) -> tuple:
        try:
            self.note(params)
            a = int(params.get("a", params.get("scalar"))) % self.q
            return a, pow(a, -1, self.q)
        except (ValueError, TypeError, AttributeError, OverflowError) as error:
            raise _Unusual from error       # as in noise


_new = object.__new__


class ForwardPlan:
    """
    A circuit ready for its shots. Threads can share it. Its rows never change, and `make_table` only adds a faster way to
    them.

    Attributes:
        q (int): The dimension.
        shots (int): The shots of a tile.
        widths (tuple): The numbers of detectors and observables.
        records (int): The M, M_X and RESET operations.
        n_blocks (int): The blocks of noise sources in a tile.
        can_change (bool): Whether the params have a table, an array or another value that its owner can change in place.
        odd (list): (is observable, column) of the detectors and observables that are not linear in the records, in the
            order of the circuit. The kernels write 0 there. After the observables they write the shifts of the records
            that these need, and `write` puts the values of the expressions in place.
        extra (int): The number of those records.
    """

    shown = None            # the records that have a column, or None for all
    of_core = False         # if True, the plan has the object of a circuit in place of its gates
    of_records = False      # if True, a fault reaches every later record of a check, so the sets would be long
    can_change = False
    odd = constants = ()
    extra = 0
    arrays = _circuit = None
    _table: bool | None = None
    _arrays = None          # of the numba twin

    @classmethod
    def of_prepared(cls, n: int, q: int, native, expected: float) -> ForwardPlan:
        """The plan of a FrameForward after prepare(), which gave `expected`. __getattr__ finds the other attributes."""
        plan = _new(cls)
        plan.n = n
        plan.q = q
        plan.native = native
        plan.expected = expected
        return plan

    def __getattr__(self, name: str):
        # Only for the attributes that `of_prepared` leaves out.
        if name == "per_word" or name == "fill_width":
            value = _digits(self.q)[name == "fill_width"]
        elif name in ("shots", "records", "widths"):
            value = getattr(self.native, name)()
        elif name == "n_blocks":
            value = self.native.block_count()
        elif name == "_lock":
            value = threading.RLock()
        else:
            raise AttributeError(f"'ForwardPlan' object has no attribute {name!r}")
        return self.__dict__.setdefault(name, value)        # one lock, also if two threads ask for it at once

    def __init__(self, n: int, q: int, native, arrays, kinds: _Kinds | None, counts: list | None,
                 of_records: bool = False, read: _Kinds | None = None):
        self.n, self.q, self.native, self.arrays = n, q, native, arrays
        self.of_records = of_records
        if read is not None:
            self.can_change = read.can_change
            if not of_records:
                self.odd, self.functions, self.extra, self.constants = read.odd, read.functions, len(read.extra), read.constants
                if self.constants:
                    # (column, constant) for the detectors, and for the observables.
                    self._own = tuple([(column, constant) for which, column, constant in self.constants if which == observable]
                                      for observable in (0, 1))
                    self._rows = {}     # of _constant_rows
        self._lock = threading.RLock()
        if kinds is None:
            self.per_word, self.fill_width = _digits(q)
            self.expected = native.prepare(self.per_word, self.fill_width, rules.MIN_EVENTS, rules.MAX_BLOCK_WORK,
                                           rules.MAX_BLOCK_EVENTS, _slow_count)
            self.shots, self.records, self.widths = native.shots(), native.records(), self._own_widths(*native.widths())
            self.n_blocks = native.block_count()
            return
        total = 0
        in_group: list = [[] for _ in kinds.groups]
        for k, count in enumerate(counts):
            if count:
                rate = kinds.kinds[k].rate
                total += count * (_ONE if rate is None else rate)
                in_group[kinds.of_kind[k]].append(k)
        self.shots = shots = rules.tile_shots(total, RATE_BITS)
        per_word, self.fill_width = _digits(q)
        keep: list = [None] * len(counts)
        blocks, self.means = [], []
        for group in sorted(range(len(in_group)), key=kinds.groups.__getitem__):
            members = in_group[group]
            if not members:
                continue
            form = kinds.groups[group][0]
            first = kinds.kinds[members[0]]
            size = sum([counts[k] for k in members])
            if form >= rules.FIRST:
                words = form - rules.FIRST
            elif q == 2:
                words = 0
            else:
                words = -(-first.rank // per_word)
            largest = first.rate
            if largest is None:
                blocks += [(form, words, group, i, 1, True, True, 0.0) for i in range(size)]
                self.means += [0] * size
                continue
            equal = True
            if len(members) > 1:
                rates = [kinds.kinds[k].rate for k in members]
                largest = max(rates)
                for k, rate in zip(members, rates):
                    if rate != largest:
                        keep[k] = (rate << 64) // largest
                        equal = False
            step = rules.block_sources(largest, shots, RATE_BITS)
            for i in range(0, size, step):
                count = min(step, size - i)
                mean = shots * count * largest
                blocks.append((form, words, group, i, count, False, equal, mean / _ONE))
                self.means.append(mean)
        cells, choices, table = [], [], []
        n_cells = n_choices = 0
        for kind, limit in zip(kinds.kinds, keep):
            if kind.form < rules.FIRST:         # a uniform Pauli needs no table
                table.append((limit, 0, kind.phase, kind.stars, 0, 0, 0))
                continue
            row = limit, kind.rank, kind.phase, kind.stars
            if kind.rows:
                bits, own = _choice_cells(kind.weights)
                table.append((*row, bits, n_cells, n_choices))
                exponents = np.zeros((1 << bits, 4), dtype=np.int64)
                exponents[:len(kind.rows)] = kind.rows
                choices.append(exponents.reshape(-1))
                n_choices += 1 << bits
            else:
                r = kind.rank
                own = np.array([(q ** r - q ** (r - 1 - t) << 64) // (q ** r - 1) for t in range(r - 1)],
                               dtype=np.uint64)
                table.append((*row, 0, n_cells, 0))
            cells.append(own)
            n_cells += len(own)
        self.cells = np.concatenate(cells) if cells else _NO_CELLS
        self.choices = np.concatenate(choices) if choices else _NO_CHOICES
        self.per_word = per_word
        self.blocks, self.kinds = blocks, table
        self.n_blocks = len(blocks)
        self.expected = total / _ONE
        if native is not None:
            native.finish(shots, self.fill_width, per_word, blocks, table, self.cells, self.choices,
                          _counter(self.means))
            self.records, self.widths = native.records(), self._own_widths(*native.widths())
        else:
            codes = arrays[0].reshape(-1, 3)[:, 0]
            self.records = int(((codes >= 14) & (codes <= 16)).sum())
            self.widths = self._own_widths(arrays[6], len(arrays[3]) - 1 - arrays[6])

    def make_table(self, sets: str | None = None) -> bool:
        """
        Makes the table of what each noise gate reaches, once. False if the table would be too large, or if the run
        through the gates is faster: when many detectors are random without noise, or when the gates reach many of a large
        number of detectors.

        Args:
            sets (str | None): "places" or "bits" makes the table again with that kind of sets even if it is slower, for
                tests. No other thread may use the plan then. The numba twin has no "bits".
        """
        if self._table is not None and not sets:
            return self._table
        # A signal handler can ask for the same table during its first build.
        # Walk the gates then. Publishing a second table could replace one
        # already in use by the shots of the nested call.
        lock = self._lock
        if lock._is_owned():
            return False
        return under_lock(lock, self._make_table, sets)

    def _make_table(self, sets):
        if self._table is None or sets:
            gates = len(self.arrays[0]) // 3 if self.native is None else self.native.gate_count()
            most = min((1 << 31) - 1, _TABLE_SIZE + 32 * gates)
            if sets:
                limits = 1 << 60, 1 << 32 if sets == "places" else 0, 1 << 60 if sets == "bits" else 0
            else:
                limits = gates // _GATES_PER_FILL, _MEAN_PLACES if self.native is None else -1, _ROW_WORDS
            if self.native is None:
                self._table = self.kernel_arrays().make_table(self, most, *limits[:2])
            else:
                self._table = self.native.make_table(most, *limits)
        return self._table

    def kernel_arrays(self):
        """The arrays of the numba twin."""
        if self._arrays is None:
            from ._frame_forward_kernel import Arrays

            self._arrays = Arrays(self)
        return self._arrays

    def takes_table(self, shots: int) -> bool:
        """
        Whether a call of this many shots uses the table. The rows are the same either way, so this rule only has to be
        fast. It uses nothing but the circuit, q and the number of shots.
        """
        return shots >= _TABLE_SHOTS[self.q > 2] and not self.of_records and not self.of_core and self.make_table()

    def ask_for_threads(self, shots: int) -> None:
        """ThreadsNotLoaded as in the function of this name."""
        ask_for_threads(shots, max(self.shots, 512), lambda: _work_ns(
            shots, self.q > 2, self.records, sum(self.widths), self.expected, self.takes_table(shots)))

    def gates(self) -> list:
        """The gates as (gate id, qudits, targets) for each run of equal ones. The target of a MUL is its number."""
        if self.native is not None:
            return self.native.gates()
        return [(code, *map(list, zip(*((a, b) for _, a, b in run))))
                for code, run in groupby(self.arrays[0].reshape(-1, 3).tolist(), key=lambda gate: gate[0])]

    def circuit(self):
        """The circuit without its noise and its detectors, made once. Nobody may change it."""
        if self._circuit is not None:
            return self._circuit
        from .circuit import Circuit

        out = Circuit(self.n, self.q)
        factors = self.native.factors() if self.native is not None else self.arrays[1].tolist()
        for code, a, b in self.gates():
            if code == _MUL:
                for qudit, number in zip(a, b):
                    out.add_gate("MUL", qudit, a=factors[2 * number])
            else:
                out.add_gates(_NAMES[code], a, *([b] if 9 <= code <= 13 else []))
        self._circuit = out
        return out

    def _own_widths(self, detectors: int, observables: int) -> tuple:
        return detectors, observables - self.extra

    def write(self, draw, det, obs, packed: bool) -> None:
        """
        Fills the arrays with all columns. draw((det, obs)) writes two arrays as the kernels do, the second one with the extra
        records and any type that holds the values.
        """
        shifts = None

        def linear(parts):
            nonlocal shifts
            det, obs = parts
            width = self.widths[1] + self.extra
            wide = np.empty((len(det), (width + 7) // 8 if packed else width), dtype=obs.dtype)
            draw((det, wide))
            shifts = self.split(wide, obs, packed)
        if self.constants:
            self.with_constants(linear if self.odd else draw, (det, obs), packed)
        else:
            (linear if self.odd else draw)((det, obs))
        if self.odd:
            self.fill_odd(shifts, det, obs, packed)

    def split(self, wide, obs, packed: bool):
        """Writes the observables of rows with the extra records to `obs`, and returns the shifts of these records."""
        own = self.widths[1]
        if not packed:
            obs[...] = wide[:, :own]
            return wide[:, own:]
        obs[...] = wide[:, :obs.shape[1]]
        if own & 7:
            obs[:, -1] &= (1 << (own & 7)) - 1
        return np.unpackbits(wide, axis=1, count=own + self.extra, bitorder="little")[:, own:]

    def fill_odd(self, shifts, det, obs, packed: bool) -> None:
        """
        Writes the values of the detectors and observables that are not linear in the records. They are functions of the
        shifts, as in simulate.
        """
        from .program import _detector_value

        for (observable, column), (function, places) in zip(self.odd, self.functions):
            out = obs if observable else det
            values = np.empty(len(out), dtype=np.int64)
            values[...] = _detector_value(function, [shifts[:, place].astype(np.int64) for place in places])
            limits = np.iinfo(out.dtype)
            if len(out) and (values.min() < limits.min or values.max() > limits.max):
                kind = "LOGICAL_OBSERVABLE" if observable else "DETECTOR"
                raise ValueError(f"{kind} {column} has a value outside the range of dtype {out.dtype}.")
            if packed:
                out[:, column >> 3] |= (values != 0).astype(np.uint8) << np.uint8(column & 7)
            else:
                out[:, column] = values

    def _constant_rows(self, observable: bool, dtype) -> tuple:
        """
        The constants of the detectors or the observables as a row of this unsigned type, with the largest value that each
        can be added to without passing q - 1. As bytes of bits with None for the type, and no second row.
        """
        key = observable, dtype
        made = self._rows.get(key)
        if made is None:
            row = np.zeros(self.widths[observable], dtype=np.int64)
            for column, constant in self._own[observable]:
                row[column] = constant
            made = ((np.packbits(row.astype(np.uint8), bitorder="little"), None) if dtype is None
                    else (row.astype(dtype), (self.q - 1 - row).astype(dtype)))
            self._rows[key] = made
        return made

    def few_constants(self, itemsize: int, packed: bool) -> bool:
        """Whether the constants touch so few values of this size that the rows are written as without them."""
        return len(self.constants) * (16 if packed else 100) <= sum(self.widths) * (1 / 8 if packed else itemsize)

    def with_constants(self, draw, outs: tuple, packed: bool) -> None:
        """
        draw(outs), which writes rows without constants, and the constants. Rows with many constants are made in the
        smallest type that holds them, since a pass over a wide output takes longer than all the rest.
        """
        small = np.min_scalar_type(2 * self.q - 1)
        count, size = len(outs[0]), outs[0].itemsize
        if packed or size <= small.itemsize or self.few_constants(size, False):
            draw(outs)
            self.add_constants(outs, packed)
            return
        parts = tuple(np.empty((count, width), dtype=small) for width in self.widths)
        draw(parts)
        self.add_constants(parts, False)
        for out, part in zip(outs, parts):
            np.copyto(out, part, casting="unsafe")

    def add_constants(self, outs: tuple, packed: bool) -> None:
        """Adds the constants of the detectors and the observables to rows of the two arrays."""
        for observable, out in enumerate(outs):
            own = self._own[observable]
            if not own or not out.size:
                continue
            # A few columns are faster one by one, although each value is then in another line of the cache.
            by_rows = len(own) * (16 if packed else 100) > out.shape[1] * out.itemsize
            if packed:
                if by_rows:
                    out ^= self._constant_rows(observable, None)[0]
                    continue
                for column, _ in own:
                    out[:, column >> 3] ^= np.uint8(1 << (column & 7))
                continue
            # Unsigned sums and differences wrap at a power of two, so a sum that does not fit is right again after - q.
            values = out.view(f"u{out.itemsize}")
            q = np.array(self.q % (1 << 8 * out.itemsize), dtype=values.dtype)
            # If 2 q fits, a sum below q gets very large with - q, so the smaller one of the two is right.
            fits = 2 * self.q <= 1 << 8 * out.itemsize
            if by_rows:
                row, last = self._constant_rows(observable, values.dtype)
                step = max(1, _ROWS_BYTES // (out.shape[1] * out.itemsize))
                spare = np.empty((min(step, len(out)), out.shape[1]), dtype=values.dtype) if fits else None
                for lo in range(0, len(out), step):
                    part = values[lo:lo + step]
                    if fits:
                        part += row
                        less = np.subtract(part, q, out=spare[:len(part)])
                        np.minimum(part, less, out=part)
                        continue
                    wraps = part > last
                    part += row
                    part -= wraps * q
                continue
            for column, constant in own:
                part = values[:, column]
                if fits:
                    total = part + values.dtype.type(constant)
                    np.minimum(total, total - q, out=part)
                    continue
                wraps = part > values.dtype.type(self.q - 1 - constant)
                part += values.dtype.type(constant)
                part -= wraps * q

    @property
    def pairs(self) -> int:
        """The pair numbers of a tile."""
        return self.n_blocks - (-(self.n + self.records) // rules.FILL_BLOCK)


def _native_class():
    native = _backend._native()
    return None if native is None else getattr(native, "FrameForward", None)


def kept_by(program, name: str) -> tuple | None:
    """
    What the program keeps as `name`, with a plan as its second entry. None if the plan was made while sdim._native could not
    be found and it can be now, so that later calls don't stay with the slower kernels.
    """
    kept = program.__dict__.get(name)
    if kept is not None:
        plan = getattr(kept[1], "noise", kept[1])
        if getattr(plan, "native", program) is None and _native_class() is not None:
            return None
    return kept


def plan_of(circuits: list, n: int, q: int, use_native: bool = True, records: bool | str = False,
            found: int | None = None) -> ForwardPlan | None:
    """
    The plan of circuits run one after the other on n qudits, or None for a circuit that is left to the frame sampler of
    `sdim.program`: one with a gate outside the qudits, or with anything that this sampler would have to refuse.

    Args:
        circuits (list): The circuits.
        n (int): The number of qudits.
        q (int): The dimension.
        use_native (bool): False leaves out the extension.
        records (bool | str): Whether the columns are the M, M_X and RESET outcomes, as shifts from the reference shot, in
            the place of the detectors and observables. MEASURED leaves out those of RESET.
        found (int | None): What FrameForward.read_plain has already said about the store, 0 or 2.
    """
    if not 2 <= q < 1 << 31:
        return None
    native = _native_class() if use_native else None
    try:
        first = kinds = _Kinds(q)       # `first` notes the factors, also when read_plain needs no kinds
        made = None
        if native is not None and len(circuits) == 1:
            # The store itself: compile_operations would first make a dict for each call.
            store = operations_of(circuits[0])
            if type(store) is _OperationStore and not store.closed:
                made = native(n, q)
                store = store.written_store()
                if found is None:
                    found = made.read_plain(store, _plain_rate, kinds.fixed_factor)
                if found == 1:
                    kinds = None
                elif found == 0:
                    made = None
                elif not (made := native(n, q)).read(store, kinds.store_row, kinds.store_factor):
                    made = None
                    first = kinds = _Kinds(q)
        arrays = None
        if made is None:
            arrays = _read_operations(circuits, n, q, kinds, use_native)
            if native is not None:
                made = native(n, q)
                made.load(*arrays)
    except _Unusual:
        return None
    shown = None
    if made is not None:
        if records == MEASURED:
            shown = _measured_rows(made.gate_rows())
            made.take_relations(np.arange(len(shown) + 1), shown, np.ones(len(shown), dtype=np.int64))
        elif records:
            made.take_records()
        plan = ForwardPlan(n, q, made, None, kinds, None if kinds is None else made.counts(len(kinds.kinds)), bool(records), first)
    else:
        if records:
            count = int(((arrays[0][::3] >= 14) & (arrays[0][::3] <= 16)).sum())
            rows = shown = np.arange(count)
            if records == MEASURED:
                rows = shown = _measured_rows(arrays[0])
            count = len(rows)
            arrays = (*arrays[:3], np.arange(count + 1), rows, np.ones(count, dtype=np.int64), count)
        counts = np.bincount(arrays[2][4::5], minlength=len(kinds.kinds)).tolist()
        plan = ForwardPlan(n, q, None, arrays, kinds, counts, bool(records), first)
    if records == MEASURED:
        plan.shown = shown
    return plan


# `records` of a plan whose columns are the M and M_X outcomes, without those of RESET.
MEASURED = "measured"


def _measured_rows(gates: np.ndarray) -> np.ndarray:
    """The places of the M and M_X records among all records, from the gates as rows (code, a, b) of one array."""
    codes = gates.reshape(-1, 3)[:, 0]
    return np.flatnonzero(codes[(codes >= 14) & (codes <= 16)] != 16)


def _fields(operations: list) -> tuple:
    """The gate ids and the qudit and target indices of a list of operations, with 0 for a missing index."""
    fields = _backend.instruction_fields(operations)
    if fields is not None:
        gate, a, b, no_a, no_b = fields
        acts = (gate >= 1) & (gate <= 18) | (gate == _MUL)
        two = (gate >= 9) & (gate <= 13) | (gate == _N2)
        if (acts & no_a | two & no_b).any():
            raise _Unusual
        return gate, a, b
    out = np.zeros((3, len(operations)), dtype=np.int64)
    try:
        for i, op in enumerate(operations):
            g = out[0, i] = op.gate_id
            if 1 <= g <= 18 or g == _MUL:
                out[1, i] = op.qudit_index
                if 9 <= g <= 13 or g == _N2:
                    out[2, i] = op.target_index
            elif g == 0 and op.qudit_index is not None:
                out[1, i] = op.qudit_index
    except (TypeError, ValueError, OverflowError) as error:
        raise _Unusual from error
    return tuple(out)


def _store_fields(circuit):
    """
    `_fields` of a circuit whose operations are still a store, and the params of operation i as a function of i. The store
    stays as it is. None for a circuit that has a list, or indices outside int64.
    """
    store = operations_of(circuit)
    if type(store) is not _OperationStore or store.closed:
        return None
    arrays = store.block_arrays()
    if arrays is None:
        return None
    ends, gates, flags, params, size, a, b = arrays[:7]
    acts = (gates >= 1) & (gates <= 18) | (gates == _MUL)
    two = (gates >= 9) & (gates <= 13) | (gates == _N2)
    if (acts & (flags & 1 == 0) | two & (flags & 2 == 0)).any():
        raise _Unusual
    block = np.repeat(np.arange(len(ends)), np.diff(ends, prepend=0))
    return (gates[block], a[:size], b[:size]), lambda i: params[block[i]]


_ABSOLUTE_RECORD = r"rec\s*\[(?!\s*-\s*0*[1-9][0-9]*\s*\])"     # rec[-0] is record 0. `re` keeps the compiled pattern.


def _read_operations(circuits: list, n: int, q: int, kinds: _Kinds, use_native: bool = True, sums_too: bool = True) -> tuple:
    """
    The arguments of FrameForward.load, from stores or lists of operations. Without sums_too the detectors and observables
    are left out, whatever they are.
    """
    from .program import _cached_linear_form, _compile_detector, _resolve_record_references

    refuse(circuits, "The frame event stream")
    gate_parts, site_parts, factors = [], [], []
    columns: tuple = ([], [])
    measured = np.empty(0, dtype=np.int64)
    n_gates = n_records = 0
    native, sums = _backend._native() if use_native else None, None
    for circuit in circuits:
        found = _store_fields(circuit)
        if found is None:
            operations = circuit.operations
            gate, a, b = _fields(operations)

            def params_of(i, operations=operations):
                return operations[i].params
        else:
            operations = None
            (gate, a, b), params_of = found
        two = (gate >= 9) & (gate <= 13) | (gate == _N2)
        noise = (gate == 17) | (gate == _N2)
        acts = (gate >= 1) & (gate <= 16) | (gate == _MUL)
        annotation = (gate == _DETECTOR) | (gate == _OBSERVABLE)
        if not (noise | acts | annotation | np.isin(gate, _SKIPPED)).all():
            raise _Unusual
        on_qudit = noise | acts | (gate == 0)       # an I does nothing, but its qudit has to exist
        a, b = np.where(on_qudit, a, 0), np.where(two, b, 0)
        if on_qudit.any() and (min(a.min(), b.min()) < -n or max(a.max(), b.max()) >= n):
            raise _Unusual
        a, b = np.where(a < 0, a + n, a), np.where(b < 0, b + n, b)
        if (two & (a == b)).any():
            raise _Unusual
        place = n_gates + np.cumsum(acts) - acts
        for at in np.flatnonzero(gate == _MUL).tolist():
            b[at] = len(factors) // 2
            factors += kinds.factor(params_of(at))
        gate_parts.append(np.stack((gate, a, b), axis=1)[acts])
        n_gates += int(acts.sum())
        # The kinds of the noise gates, made once for each dict of params.
        at_noise = np.flatnonzero(noise)
        params = list(map(params_of, at_noise.tolist()))
        two_noise = gate[at_noise] == _N2
        ids = 2 * np.array(list(map(id, params)), dtype=np.int64) + two_noise
        _, where, which = np.unique(ids, return_index=True, return_inverse=True)
        found = np.empty((len(where), 2), dtype=np.int64)
        for k in np.argsort(where).tolist():        # in the order of the circuit
            found[k] = kinds.noise(params[where[k]], bool(two_noise[where[k]])) or (-1, -1)
        group, kind = found[which.reshape(-1)].T
        sites = np.stack((group, place[at_noise], a[at_noise], b[at_noise], kind), axis=1)
        site_parts.append(sites[group >= 0])
        # The number of the record of each M and M_X.
        recorded = (gate >= 14) & (gate <= 16)
        number = n_records + np.cumsum(recorded) - recorded
        measuring = recorded & (gate != 16)
        seen = len(measured) + np.cumsum(measuring)
        measured = np.concatenate((measured, number[measuring]))
        n_records += int(recorded.sum())
        at_sums = np.flatnonzero(annotation & sums_too)
        if native is not None and sums_too and type(operations) is list and len(circuits) == 1:
            sums = native.read_list_sums(operations, at_sums, seen[at_sums].astype(np.int64), measured, _OBSERVABLE, q)
            if sums is not None:
                break
        known: dict = {}        # the constant of a text, and how far it looks back with its coefficients

        def add_column(at, constant, terms, gate=gate):
            observable = int(gate[at] == _OBSERVABLE)
            if constant:
                kinds.constants.append((observable, len(columns[observable]), constant))
            columns[observable].append(terms)
        for at in at_sums.tolist():
            before = int(seen[at])
            try:
                text = params_of(at)["expr"]
                form = known.get(text) if type(text) is str else None
                if form is not None:
                    if form[1] and max(form[1])[0] > before:
                        raise _Unusual      # a record that does not exist
                    add_column(at, form[0], [(int(measured[before - back]), c) for back, c in form[1]])
                    continue
                source, used = _resolve_record_references(text, before, "DETECTOR")
                form = _cached_linear_form(source, q)
                # A source that does not compile as a whole is another expression than the one that was read.
                function = _compile_detector(source, q)
                whole = hasattr(function, "compiled_from")
            except (ValueError, TypeError, KeyError, SyntaxError) as error:
                raise _Unusual from error
            if not whole:
                raise _Unusual
            if form is None:
                observable = int(gate[at] == _OBSERVABLE)
                kinds.odd.append((bool(observable), len(columns[observable])))
                kinds.functions.append((function, [kinds.extra.setdefault(int(measured[record]), len(kinds.extra)) for record in used]))
                add_column(at, 0, [])
                continue
            terms = [(used[j], c) for j, c in form[1].items()]
            add_column(at, int(form[0]) % q, [(int(measured[record]), c) for record, c in terms])
            if type(text) is str and not re.search(_ABSOLUTE_RECORD, text):
                known[text] = int(form[0]) % q, [(before - int(record), c) for record, c in terms]
    gates = np.concatenate(gate_parts).reshape(-1) if gate_parts else np.empty(0, dtype=np.int64)
    sites = np.concatenate(site_parts).reshape(-1) if site_parts else np.empty(0, dtype=np.int64)
    if sums is not None:
        return gates, np.array(factors, dtype=np.int64), sites, *sums
    ends, rows, coefs = [0], [], []
    for column in columns[0] + columns[1] + [[(record, 1)] for record in kinds.extra]:
        rows += [j for j, _ in column]
        coefs += [c for _, c in column]
        ends.append(len(rows))
    return (gates, np.array(factors, dtype=np.int64), sites,
            *(np.array(part, dtype=np.int64) for part in (ends, rows, coefs)), len(columns[0]))


# The gates of a plan by id.
_NAMES = {1: "X", 2: "X_INV", 3: "Z", 4: "Z_INV", 5: "H", 6: "H_INV", 7: "P", 8: "P_INV", 9: "CNOT", 10: "CNOT_INV",
          11: "CZ", 12: "CZ_INV", 13: "SWAP", 14: "M", 15: "M_X", 16: "RESET"}


class PendingFrame:
    """
    The reference shot of a call, in the place of a `sdim.program._PendingReference`: it runs from a 64-bit number when
    the program's results or tableau are read. The gates are those of the plan, so later changes of the circuits do not
    matter.
    """

    # Whether the results and the tableau of the program are still those of this shot.
    results = tableau = True

    def __init__(self, plan: ForwardPlan, seed: int, initial):
        self.plan, self.seed, self.initial = plan, seed, initial

    @property
    def cache(self):
        """What has the attribute `size`, as the cache of a _PendingReference does."""
        return self

    @property
    def size(self) -> tuple:
        return self.plan.n, self.plan.q

    def shot(self):
        """A Program whose last shot is the reference shot."""
        from .program import Program, SimulationOptions
        from .tableau._draws import with_private_draws

        helper = Program(self.plan.circuit(), None if self.initial is None else self.initial)
        with_private_draws(random.Random(self.seed), lambda: helper._simulate_tableau(SimulationOptions(shots=1)))
        return helper

    def values(self, results: list) -> np.ndarray:
        """The outcomes of `Program.measurement_results` in the order of the circuit."""
        rounds = [iter(own) for own in results]
        return np.array([next(rounds[a])[0].measurement_value
                         for code, own, _ in self.plan.gates() if 14 <= code <= 16 for a in own], dtype=np.int64)


class FixedFrame(PendingFrame):
    """
    A PendingFrame at composite q whose random outcomes are the least allowed ones of each prime power of q, as those of
    `Program._composite_frame_shots`, which says why one such shot is enough. The plan keeps the outcomes for later calls.
    `seed` is for `Program.simulate`, whose first shot is one of its results and so has to be drawn.
    """

    def __init__(self, plan: ForwardPlan, seed: int, initial):
        super().__init__(plan, seed, None if type(initial) is PendingWeyl or _is_default(initial) else initial)

    @property
    def fixed_records(self):
        """The records from sdim._native, or None if the tableau has to run the shot."""
        kept = self.plan.__dict__
        if self.initial is not None:
            return None
        if "_fixed_records" not in kept:
            # This read holds the program lock. The plan's own circuit is a store made with add_gates,
            # so it needs neither the reader of listed instructions nor a first import of _circuit_core.
            found = _circuit_object.held_core(self.plan.circuit()) if _backend._native() is not None else None
            kept["_fixed_records"] = None if found is None else _circuit_object.fixed_reference(found[0], self.plan.q)
        return kept["_fixed_records"]

    def default_tableau(self):
        """A tableau of |0...0>, for the final blocks of the shot."""
        return WeylTableau(self.plan.n, self.plan.q)

    def shot(self):
        from .program import Program

        helper = Program(self.plan.circuit(), self.default_tableau() if self.initial is None else self.initial)
        helper._run_fixed_reference()
        return helper


def _is_default(tableau) -> bool:
    """Whether a tableau is that of |0...0> with the Z of each qudit as its generators."""
    return not (tableau.x_block.any() or tableau.phase_vector.any()) and same_array(
        tableau.z_block, np.eye(tableau.num_qudits, dtype=tableau.z_block.dtype))


def _pending(plan: ForwardPlan, initial, seed: int) -> PendingFrame:
    """The reference shot of a call that starts in `initial`. The seed is drawn also where the shot has no use for it."""
    from . import program

    if type(initial) is PendingIdentity:
        return PendingFrame(plan, seed, None)
    if _streams.COMPOSITE and type(initial) in (PendingWeyl, WeylTableau):
        made = FixedFrame(plan, seed, initial)
        made.initial = copy.deepcopy(made.initial)
        return made
    return PendingFrame(plan, seed, None if type(initial) is PendingWeyl else copy.deepcopy(initial))


class ForwardShots:
    """The shots of a plan and a seed, in order, as a source of `sdim.program._ArraySampler`."""

    def __init__(self, plan: ForwardPlan, seed, shots: int, isa: str | None = None,
                 from_table: bool | None = None):
        shots = operator.index(shots)       # a NumPy integer would wrap in the sums below
        self.plan, self.shots, self.dimension = plan, shots, plan.q
        native = _backend._native()
        key = native.seed_stream_key(seed) if native is not None and type(seed) is int else None
        if key is None:
            from ._tasks import _stream_key

            key = _stream_key(seed)
        start, gamma = key
        self.key = int(start), int(gamma)
        self.position = 0
        # Rows do not depend on where a call begins, but whole runs cost less.
        self.alignment = max(plan.shots, 512)
        self.piece = 1 << 62
        self.isa = isa or _backend.native_isa()
        self._lock = threading.RLock()
        if from_table is None:
            from_table = plan.takes_table(shots)
        self.from_table = bool(from_table)
        self._check_end(shots)

    def _check_end(self, shots: int) -> None:
        if shots >> 63 or (shots // self.plan.shots + 1) * max(1, self.plan.pairs) > events.MAX_PAIRS:
            raise ValueError("the stream of this seed has no more shots")

    def next(self, count: int) -> tuple:
        count = operator.index(count)
        return alone_under_lock(self._lock, self._take, count)

    def _take(self, count: int) -> tuple:
        first = self.position
        self.position = first + count
        return first, count

    def fill(self, records: tuple, outs, packed: bool, threads: int | None = None, reference=None) -> None:
        """
        Writes the rows of the shots (first, count) to the arrays of the detectors and the observables. With the extension it adds
        `reference` to each row of the first one, which can be packed only for a plan of the object of a circuit.
        """
        first, count = map(operator.index, records)
        plan = self.plan
        self._check_end(first + count)
        det, obs = outs
        write = _backend.WRITE_ALL if reference is not None else _backend.write_of(det.strides[0], det.nbytes + obs.nbytes)

        def draw(lo, hi, parts, write):
            if plan.native is None:
                from ._frame_forward_kernel import write_rows

                write_rows(plan, self.key, first + lo, hi - lo, *parts, packed, self.from_table)
                return
            if plan.of_core:
                words = int(min(_MOST_EVENTS / (64 * plan.expected + 1), 8))
                plan.native.sample_object(*self.key, first + lo, hi - lo, parts[0], None if plan.of_records else parts[1], packed, words,
                                          self.isa, reference)
                return
            plan.native.sample(*self.key, first + lo, hi - lo, *parts, packed, self.isa, self.from_table, write)
            if reference is not None:
                _backend._native().add_reference(parts[0], reference, plan.q, self.isa)

        def task(lo, hi):
            if not plan.constants and not plan.odd:
                draw(lo, hi, (det[lo:hi], obs[lo:hi]), write)
                return
            # In steps that stay in the caches, which meet at multiples of the alignment in the stream. Many constants, and
            # detectors that are not linear, read the rows again, so those are not written around the caches.
            how = write if not plan.odd and plan.few_constants(det.itemsize, packed) else _backend.WRITE_ALL
            while lo < hi:
                to = min(hi, lo + _CONSTANT_SHOTS - (first + lo) % self.alignment)
                plan.write(partial(draw, lo, to, write=how), det[lo:to], obs[lo:to], packed)
                lo = to

        size = self.alignment
        parts = 1
        if count > size:
            from ._lazy_jit import thread_count

            work = _work_ns(count, plan.q > 2, plan.records, sum(plan.widths), plan.expected, self.from_table)
            threads = min(thread_count() if threads is None else threads, max(1, int(work / _THREAD_NS)))
            parts = 1 if threads <= 1 else min(4 * threads, -(-count // size))
        if parts == 1:
            task(0, count)
            return
        from ._tasks import _run_tasks

        # The parts meet at multiples of `size` in the stream.
        groups = -(-(first % size + count) // size)
        edges = [min(count, max(0, groups * i // parts * size - first % size)) for i in range(parts + 1)]
        edges[-1] = count
        _run_tasks(lambda i: task(edges[i], edges[i + 1]) if edges[i] < edges[i + 1] else None, parts, threads)


class CoreShots(ForwardShots):
    """The same rows from the frames that a circuit object keeps (see _circuit_core.core_frame)."""

    def __init__(self, frame, seed: int, shots: int, isa: str | None = None):
        super().__init__(frame, seed, shots, isa, False)

    def fill(self, records: tuple, outs, packed: bool) -> None:
        """Writes the rows of the shots (first, count) to the arrays of the detectors and the observables."""
        first, count = map(operator.index, records)
        self.plan.fill(*self.key, first, count, *outs, packed, _circuit_core()._share_shots, self.isa)


def _draw_seed(calls=None) -> int:
    """_random.draw_seed, without the arrays that randint makes."""
    # SmallCalls takes NumPy's lock, draws and releases it in one native call.
    # Don't ask NumPy for its generator while numpy.random itself is loading (see _small_generator).
    if "random" in vars(np):
        seed = _next_seed or getattr(_small_calls() if calls is None else calls, "_seed", None)
        if seed is not None:
            return seed()
    return draw_seed()


_DEFAULT_DRAW_SEED = _draw_seed


@lru_cache(maxsize=64)
def _small_facts(q: int) -> tuple:
    """What SmallCalls.first takes for a dimension after the store: q, _digits(q) and the factor of a MUL gate."""
    return q, *_digits(q), _Kinds(q).fixed_factor


_made_calls: tuple = (None, None)      # the extension and its SmallCalls
_next_seed = None                      # their `_seed`, kept since finding it costs a third of the draw


def _small_generator():
    """NumPy's global bit generator, for SmallCalls to draw from, or the drawn 64 bits while it is not loaded."""
    if "random" in vars(np):
        return np.random.get_bit_generator()
    return draw_seed()


# What SmallCalls draws from, or None before NumPy 1.24, which brought get_bit_generator. Those releases load
# numpy.random with `import numpy`, so a process without it is not one of them.
_bit_generator = (None if "random" in vars(np) and not hasattr(np.random, "get_bit_generator")
                  else _small_generator)


def _small_calls():
    """The SmallCalls of the extension (native/src/frame_small.cpp), or None without it."""
    global _made_calls, _next_seed
    native = _backend._native()
    known, calls = _made_calls
    if known is not native:
        if _bit_generator is None or not hasattr(native, "SmallCalls"):
            calls = None
        else:
            calls = native.SmallCalls(_backend.native_isa(), _plain_rate, _slow_count, rules.MIN_EVENTS, rules.MAX_BLOCK_WORK,
                                      rules.MAX_BLOCK_EVENTS, _bit_generator, _backend.output_empty)
        _made_calls, _next_seed = (native, calls), getattr(calls, "_seed", None)
    return calls


def takes_few(store) -> bool:
    """
    Whether few_detectors of _circuit_core is the faster way for an open store. FrameForward reads the arrays about as fast, but it writes loops
    out, and there are no arrays yet for a text that has only been read as an object.
    """
    if store.unread is not None:
        return True
    if not store.folded:
        return False
    # Written out, a long circuit takes more memory than time. Those with more operations don't come here (see in_blocks).
    return len(store.rows) >= 32 * 512


def is_small(shots: int, detectors: int, observables: int, dtype, bit_packed: bool, work: float) -> bool:
    """
    Whether a call of more than `sdim.program._FEW_SHOTS` shots takes the way of few. That one has one thread and writes through the
    caches, so it is for little `work` in ns and few bytes. It saves about 0.02 ms.
    """
    # Detector and observable rows are packed separately. Each can have a partial final byte.
    size = (detectors + 7) // 8 + (observables + 7) // 8 if bit_packed else (detectors + observables) * dtype.itemsize
    return shots * size <= _SMALL_BYTES and work < 2 * _THREAD_NS


def _finish_object(state, made):
    det, obs, state["_pending_reference"] = made
    state["_reference_records"] = state["_measurement_results"] = None
    state.pop("_lazy_tableau", None)
    state["_stabilizer_tableau"] = None
    return det, obs


LOAD_CORE = object()
LOAD_TASKS = object()


def few_detectors(program, shots: int, dtype, bit_packed: bool, more: bool = False):
    """
    The arrays of `Program.sample_detectors` for at most `sdim.program._FEW_SHOTS` shots, None for a call that
    `frame_sampler` has to look at, or False if that would refuse the circuits. The caller holds the lock of the program.
    With `more` there are more shots, up to `sdim.program._MORE_SHOTS`. They need a plan from an earlier call, see is_small.
    It gives LOAD_CORE, with nothing done, for a circuit that needs sdim._circuit_core before it is loaded.
    It gives what `frame_sampler` gives and leaves the program
    and both generators in the same state, with less work before the first shot.
    """
    bit_packed = bool(bit_packed)
    calls = _small_calls()
    state = program.__dict__
    if calls is None or type(state.get("initial_tableau")) not in (PendingIdentity, PendingWeyl):
        return None
    last = state.get("_pending_reference")
    if type(last) in (PendingFrame, FixedFrame) and last.tableau:
        n, q = last.plan.n, last.plan.q
    elif last is None and "_lazy_tableau" not in state and type(now := state["_stabilizer_tableau"]) in (PendingIdentity, PendingWeyl):
        n, q = now.num_qudits, now.dimension
    else:
        n, q = program._tableau_size()
    circuits = program.circuits
    if len(circuits) != 1 or (circuit := circuits[0]).dimension != q:
        return None
    if (_circuit_object._loaded_core is None and type(store := operations_of(circuit)) is _OperationStore
            and (store.unread is not None or store.folded)):
        return LOAD_CORE
    given, dtype = dtype, _sample_dtype(dtype, q)
    # The conversion can run code of the user that sets other circuits. That of a dtype object, as in the second call, can't.
    if (len(circuits := program.circuits) != 1 or circuits[0] is not circuit) and not isinstance(given, np.dtype):
        return few_detectors(program, shots, dtype, bit_packed, more)
    if bit_packed:
        _check_bit_packed(q)
    store = operations_of(circuit)
    kept = kept_by(program, "_forward_plan")
    plan = found = None
    if type(store) is _OperationStore and not store.closed:
        # An unchanged, previously compiled text needs only one view of the
        # object. Declining leaves both seeds untouched for the usual path.
        if (kept is None and (text := store.unread) is not None and text[1][2].get("frames") and _runs_objects()
                and (made := _circuit_core().repeat_text(circuit, store, shots, n, q, dtype, bit_packed,
                                                         more, program._reference_seed, calls))):
            return _finish_object(state, made)
        # Calls go from the pending ones to the rows, so in this order none is missed.
        pending = 0 if store.unread is not None else len(store.pending)
        again = kept is not None and kept[0][0] is store and not store.folded and kept[0][1:] == _store_key(store, n, q, False)[1:]
        if again and kept[2]:           # else _kept_plan looks for dicts first
            plan = kept[1]
        if more and plan is None:
            # The frames of an object share the shots among threads by themselves.
            widths = None if again or store.unread is None or not _runs_objects() else _circuit_core().framed_columns(circuit)
            if widths is None or not is_small(shots, *widths, dtype, bit_packed, 0):
                return None
        elif more:
            if type(plan) is not ForwardPlan or plan.native is None:
                return None
            detectors, observables = plan.widths
            observables += plan.extra
            work = _work_ns(shots, q > 2, plan.records, detectors + observables, plan.expected, plan.takes_table(shots))
            if not is_small(shots, detectors, observables, dtype, bit_packed, work):
                return None
        if plan is None and store.unread is None:       # a .chp file has no observable of several lines
            refuse(circuits, "The frame event stream")
        # A store written out in full has no loop or unread text for
        # in_blocks. Avoid loading the object engine on that first draw.
        if (plan is None and not again and (store.unread is not None or store.folded) and _runs_objects()
                and _circuit_core().in_blocks(circuit, shots, bit_packed, shots >= _TABLE_SHOTS[q > 2])):
            return None             # frame_sampler asks the same
        if (plan is None and not again and (shots < _TABLE_SHOTS[q > 2] or store.unread is not None) and takes_few(store)
                and (made := _circuit_core().few_detectors(circuit, shots, n, dtype, bit_packed, program._reference_seed))):
            return _finish_object(state, made)
        if plan is None and not again and not more and shots < _TABLE_SHOTS[q > 2] and q < 1 << 31 and (kept is None or kept[0][0] != "copy"):
            if pending or store.folded:
                store._packed()
            key = _store_key(store, n, q, False)
            found = calls.first(store, n, *_small_facts(q), shots, dtype, bit_packed)
            if type(found) is tuple:
                native, rows, det, obs, expected = found
                plan = ForwardPlan.of_prepared(n, q, native, expected)
                # The rows that it read, with their size as len(store.rows) has it.
                state["_forward_plan"] = (*key[:2], rows << 5, 0, *key[4:]), plan, False
            elif found < 0:
                found = None
    if more and plan is None:
        return None
    if type(found) is not tuple:
        if type(plan) is _Refused:
            return False
        if plan is None:
            from .program import _under_circuit

            plan = _under_circuit(circuit, _kept_plan, program, circuits, n, q, False, found)
        if plan is None:
            return False
        if plan.native is None:
            return None
        det, obs = calls.again(plan.native, shots, dtype, bit_packed, plan.takes_table(shots))
        if plan.odd:
            wide, own = obs, plan.widths[1]
            obs = _backend.output_empty((shots, (own + 7) // 8 if bit_packed else own), wide.dtype)
            shifts = plan.split(wide, obs, bit_packed)
        if plan.constants:
            plan.add_constants((det, obs), bit_packed)
        if plan.odd:
            plan.fill_odd(shifts, det, obs, bit_packed)
    state["_pending_reference"] = _pending(plan, state["initial_tableau"], program._reference_seed())
    state["_reference_records"] = state["_measurement_results"] = None
    state.pop("_lazy_tableau", None)
    state["_stabilizer_tableau"] = None
    return det, obs


def plain_detectors(program, shots: int, dtype, bit_packed: bool, few: bool, tasks_ready: bool):
    """
    The first batch of a plain circuit, while the program and circuit locks are held. No text or loops, and short
    enough that object_plan would decline, so we need neither the object nor its module. Leave other calls to
    sample_detectors, which loads the module outside both locks before trying the other samplers.
    """
    circuits = program.circuits
    if (type(circuits) is not list or len(circuits) != 1 or type(circuit := circuits[0]) is not Circuit
            or type(store := operations_of(circuit)) is not _OperationStore or store.closed
            or store.unread is not None or store.folded
            or type(program.__dict__.get("initial_tableau")) not in (PendingIdentity, PendingWeyl)
            or program.__dict__.get("_event_sums") is not None):
        return None
    if store.pending:
        store._pack()
    # The last row ends at the number of operations. One add_gates call can have many.
    if (store.folded or store.odd or store.pending or store.unread is not None
            or store.rows and _ROW.unpack_from(store.rows, -_ROW.size)[2] > _circuit_object._MOST_WRITTEN):
        return None
    refuse(circuits, "This way of sampling")
    n, q = program._tableau_size()
    if circuit.dimension != q:
        return None
    dtype = _sample_dtype(dtype, q)
    if bit_packed:
        _check_bit_packed(q)
    plan = _kept_plan(program, circuits, n, q, False)
    if plan is None or plan.native is None:
        return None
    # Use the one-thread call on the same terms as few_detectors on a later draw.
    detectors, observables = plan.widths
    table = plan.takes_table(shots)
    work = _work_ns(shots, q > 2, plan.records, detectors + observables, plan.expected, table)
    if (few and not plan.odd and not plan.constants
            and is_small(shots, detectors, observables, dtype, bit_packed, work) and (calls := _small_calls()) is not None):
        det, obs = calls.again(plan.native, shots, dtype, bit_packed, table)
        pending = _pending(plan, program.__dict__["initial_tableau"], program._reference_seed())
        return _finish_object(program.__dict__, (det, obs, pending))
    # ForwardShots.fill may split the work. Load the workers outside both locks before drawing either seed.
    if not tasks_ready and work >= 2 * _THREAD_NS and shots > max(plan.shots, 512):
        return LOAD_TASKS
    sampler = program._forward_sampler(lambda: frame_sampler(program, shots, True, bit_packed, plain_plan=plan),
                                       None, dtype, bit_packed)
    return None if sampler is None else sampler.take(shots)


def frame_sampler(program, shots: int, detectors: bool, bit_packed: bool, reset_columns: bool = True,
                  *, plain_plan: ForwardPlan | None = None, locked: bool = False):
    """
    The source, the compute function and the widths of an `_ArraySampler` for a call of a Program, or None for one that is
    left to the other frame sampler. Nothing has been drawn then, and nothing about the program has changed.

    A call takes one draw of 64 bits from NumPy's global generator and one from `random`. `locked` is for a caller that gives its locks
    back and calls again after ThreadsNotLoaded (see ask_for_threads).
    """
    n, q = program._tableau_size()
    circuits = program.circuits
    if not program._starts_in_basis_state() or any(circuit.dimension != q for circuit in circuits):
        return None
    if not detectors and not _streams.FRAMES and program._keeps_fixed_reference():
        return None         # the other frame sampler has the fixed reference too
    initial = program.__dict__.get("initial_tableau")
    if type(initial) is not PendingWeyl:
        initial = program._shot_initial()
    made = frame = None
    if (plain_plan is None and (detectors or reset_columns) and len(circuits) == 1
            and type(initial) is PendingIdentity and _runs_objects()):
        core = _circuit_core()
        blocks = detectors and core.in_blocks(circuits[0], shots, bit_packed, shots >= _TABLE_SHOTS[q > 2])
        made = core.object_plan(circuits[0], n, detectors, blocks)
        if made is None and detectors:
            frame = core.text_frame(circuits[0], n, shots)
    if frame is not None:
        from ._object_shot import PendingShot

        core, frame = frame
        if locked:
            ask_for_threads(shots, max(frame.shots, 512), lambda: _work_ns(shots, *frame.work))
        source = CoreShots(frame, _draw_seed(), shots)
        source.pending = program._pending_reference = PendingShot(core, program._reference_seed())
        program._measurement_results = program._stabilizer_tableau = None
        widths = core.totals()[3:]
        return source, lambda records, outs: source.fill(records, outs, bit_packed), widths
    if made is not None:
        core, plan = made
        if locked:
            plan.ask_for_threads(shots)
        seed = _draw_seed()
        from ._object_shot import PendingShot

        pending = PendingShot(core, program._reference_seed())
    else:
        plan = plain_plan
        if plan is None:
            plan = _kept_plan(program, circuits, n, q, not detectors if reset_columns or detectors else MEASURED)
        if plan is None:
            return None
        if locked:
            plan.ask_for_threads(shots)
        seed = _draw_seed()
        pending = _pending(plan, initial, program._reference_seed())
    source = ForwardShots(plan, seed, shots)
    source.pending = program._pending_reference = pending
    program._measurement_results = program._stabilizer_tableau = None
    if detectors:
        def compute(records, outs):
            source.fill(records, outs, bit_packed)
        return source, compute, plan.widths
    # The records themselves need a reference shot at once.
    first_row = None
    if _streams.FRAMES and isprime(q) and not is_long(circuits):    # the fixed shot would write the loops of a long one out
        reference, deterministic = _zero_records(circuits, plan, initial)
        first_row = _first_row(program, circuits, plan, initial, seed, reference, deterministic)
    elif made is not None:
        reference = _circuit_core().reference_records(core, pending.seed)
    elif type(pending) is FixedFrame:
        reference = _fixed_values(circuits, plan, pending)
    else:
        reference = _reference_of(circuits, plan, pending)
        if reference is None:
            reference = pending.values(program.measurement_results)
    if made is None and plan.shown is not None:
        reference = reference[plan.shown]
    in_run = plan.of_core or not bit_packed
    packed = None if in_run else np.packbits(reference.astype(np.uint8), bitorder="little")

    def write(records, out):
        source.fill(records, (out, out[:, :0]), bit_packed, reference=reference if in_run else None)
        if not in_run:
            out ^= packed
            return
        if plan.native is not None:
            return
        for lo in range(0, len(out), 1024):
            part = out[lo:lo + 1024]
            part[...] = (part.astype(np.int64) + reference) % q

    def compute(records, outs):
        out, = outs
        write(records, out)
        if first_row is not None and records[0] == 0 and records[1] > 0:
            first_row(out[0], bit_packed)
    return source, compute, plan.widths[:1]


# Raw records of circuits with more operations than this come from the forward run here, and shorter ones from the tables of
# sdim._measurement_records. The forward run doesn't write loops out: its first call is faster on codes and takes less memory.
# The tables are faster for later calls, and for all calls of a random circuit. The two draw other rows for a seed, so the rule
# only counts operations, which are as many in every form of a circuit.
_LONG = 1 << 22


def is_long(circuits: list) -> bool:
    """Whether circuits have more than _LONG operations, with their loops counted and left as they are."""
    native, total = _backend._native(), 0
    for circuit in circuits:
        store = operations_of(circuit)
        if type(store) is not _OperationStore or store.closed:
            total += len(circuit.operations)
        elif (unread := store.unread) is not None:
            total += unread[1][0].totals()[0]
        else:
            length = -2 if native is None or store.odd or store.pending else native.store_length(store)
            if length == -1:
                return True
            total += len(store) if length < 0 else length
    return total > _LONG


@lru_cache(maxsize=1)
def _object_runner():
    from .tableau import tableau_runner
    return tableau_runner


def _runs_objects() -> bool:
    """Whether the reference shot may run on the object of a circuit."""
    if _backend._native() is None:
        return False
    # Resolve the module once. Its native and JIT flags are live settings.
    runner = _object_runner()
    return bool(runner._NATIVE_RUN and runner.JIT_ENABLED)


def _zero_records(circuits: list, plan: ForwardPlan, initial) -> tuple:
    """
    The records of the shot without noise whose random outcomes are all 0, for a prime q, and whether each is deterministic. They
    depend on the circuit and its start alone, so the plan keeps them.
    """
    from .tableau._draws import zero_outcomes

    default = type(initial) is PendingIdentity
    if default and (kept := plan.__dict__.get("_zero_records")) is not None:
        return kept
    made = _logged_shot(circuits, plan) if default else None
    if made is None:
        made = _quiet_shot(circuits, plan, initial, zero_outcomes())
    if default:
        plan.__dict__["_zero_records"] = made
    return made


# The most bytes of a log that a plan keeps.
_MOST_LOG_BYTES = 1 << 26


def _logged_shot(circuits: list, plan: ForwardPlan) -> tuple | None:
    """`_zero_records` from |0> with a log of the phases in `plan._log`, for `_first_row`. None if the extension has no log for it."""
    from .program import _records_needed_cached
    from .tableau import tableau_runner

    native = _backend._native()
    if native is None or plan.q == 2 or len(circuits) != 1 or not tableau_runner.columns_run(plan.n, plan.q):
        return None
    store = operations_of(circuits[0])
    if type(store) is not _OperationStore or store.closed or not tableau_runner.written_out(store):
        return None
    made = native.flat_store_log(store, store._derived, plan.n, plan.q, _records_needed_cached, _backend.native_isa(), _MOST_LOG_BYTES)
    if made is None:
        return None
    values, deterministic, log = made
    if log is not None and log.records == plan.records:
        plan.__dict__["_log"] = log
    return values[:plan.records], deterministic[:plan.records]


def _quiet_shot(circuits: list, plan: ForwardPlan, initial, outcomes) -> tuple:
    """The records of the shot without noise whose random outcomes come from `outcomes`, and whether each is deterministic."""
    from ._measurement_records import _shot
    from .tableau._draws import with_private_draws

    default = type(initial) is PendingIdentity

    # A signal handler can add gates after the plan was made. Those come last, and so do their records.
    store = operations_of(circuits[0]) if default and len(circuits) == 1 else None
    if type(store) is _OperationStore and not store.closed:
        # The run without a tableau.
        from .program import _records_needed_cached
        from .tableau.tableau_runner import flat_shot

        ran = with_private_draws(outcomes, lambda: flat_shot(store, PendingIdentity(plan.n, plan.q), False, _records_needed_cached))
        if ran is not None:
            return tuple(part[:plan.records] for part in ran[1].arrays()[1:3])
    return _shot(circuits, None if default else initial, plan.records, outcomes)


def _first_row(program, circuits: list, plan: ForwardPlan, initial, seed: int, reference: np.ndarray, deterministic: np.ndarray):
    """
    What turns the first row of a call at a prime q into the one whose random records are the fills of a seed, as in
    `sdim._measurement_records`, by "The first row" in docs/design/measurement-records.md. A function of the row, in the
    layout of the output.
    """
    q, shown = plan.q, plan.shown
    log = plan.__dict__.get("_log") if type(initial) is PendingIdentity else None
    whole = plan
    if shown is not None:       # the log also has the records of RESET
        whole = plan.__dict__.get("_whole")
        if whole is None:
            whole = plan.__dict__["_whole"] = plan_of(circuits, plan.n, q, records=True)

    def change() -> np.ndarray:
        """What the frame of the first shot adds to the records of the reference."""
        row = np.empty((1, whole.widths[0]), dtype=np.int64)
        ForwardShots(whole, seed, 1).fill((0, 1), (row, row[:, :0]), False)
        return row[0, :len(reference)]

    made = None
    if log is None:
        # At once, since the owner can change the circuit before the first row is written.
        made = _shot_with(circuits, plan, initial, seed, change(), deterministic)

    def write(out, packed: bool) -> None:
        if made is not None:
            row = made
        else:
            if shown is not None:
                row = (change() + reference) % q
            elif packed:
                row = np.unpackbits(out, count=len(reference), bitorder="little").astype(np.int64)
            else:
                row = out.astype(np.int64)
            log.fill(seed, row)
        if shown is not None:
            row = row[shown]
        out[...] = np.packbits(row.astype(np.uint8), bitorder="little") if packed else row
    return write


def _shot_with(circuits: list, plan: ForwardPlan, initial, seed: int, change: np.ndarray, deterministic: np.ndarray) -> np.ndarray:
    """The records of a shot that differs from one without noise by `change`, and whose random records are the fills of the seed."""
    from .tableau._draws import SymbolOutcomes

    values, _ = _quiet_shot(circuits, plan, initial, SymbolOutcomes(plan.q, seed, change[~deterministic]))
    return (values + change) % plan.q


def _fixed_values(circuits: list, plan: ForwardPlan, pending: FixedFrame) -> np.ndarray:
    """
    The records of the fixed shot at composite q. They depend on the circuit and its start alone, so the plan keeps those from |0>.
    Another program runs the shot. It still waits in this one, so `Program.simulate` knows that it has to draw its first shot.
    """
    kept = plan.__dict__
    if pending.initial is not None:
        return pending.values(pending.shot().measurement_results)
    if "_fixed_values" not in kept:
        if "_fixed_records" not in kept and len(circuits) == 1:
            kept["_fixed_records"] = _circuit_core().composite_reference(circuits[0])
        records = pending.fixed_records
        kept["_fixed_values"] = (pending.values(pending.shot().measurement_results) if records is None
                                 else records.arrays()[1][:plan.records])
    return kept["_fixed_values"]


def _reference_of(circuits: list, plan: ForwardPlan, pending: PendingFrame):
    """The outcomes that `pending` gives, from the object of the circuit, or None. The results and the tableau then still wait."""
    if len(circuits) != 1 or pending.initial is not None or not _runs_objects():
        return None
    core = _circuit_core()
    held = core.held_core(circuits[0])
    # The circuit can have grown since the plan was made. Without another outcome that changes nothing here.
    if held is None or held[0].num_qudits != plan.n or held[0].totals()[2] != plan.records:
        return None
    return core.reference_records(held[0], pending.seed)


class _NoCopy:
    """In the place of `_snapshot` for circuits whose params cannot be copied. They are read again at every call."""

    @staticmethod
    def same_circuits(circuits: list) -> bool:
        return False


def _snapshot(circuits: list):
    """What the plan of these circuits depends on, with `same_circuits(circuits)` to compare it later."""
    from .program import _FrameCache

    made = object.__new__(_FrameCache)
    try:
        made.circuits, made.fields, params, copies, plain, _ = _FrameCache.snapshot_and_kind(circuits)
    except Exception as caught:
        if raised_by_signal_handler(caught):
            raise
        return _NoCopy()
    made.params, made.param_copies, made.store_params = params, copies, ()
    made.params_by_kind = (params, copies, [], []) if plain else ([], [], params, copies)
    return made


class _Refused:
    """In the place of the plan of circuits that `plan_of` leaves to the other sampler, so that they are read once."""

    odd = constants = ()


def _params_can_change(store) -> bool:
    """Whether the owner of an open store can change one of its params in place. A dict counts, whatever it holds."""
    return not all(all(map(_is_fixed, value)) if type(value) is tuple else _is_fixed(value) for value in store.params)


def _kept_plan(program, circuits: list, n: int, q: int, records: bool | str, found: int | None = None) -> ForwardPlan | None:
    """`plan_of` for a call, or the answer of the call before it if nothing can have changed since. See plan_of for `found`."""
    made = _kept_answer(program, circuits, n, q, records, found)
    return None if type(made) is _Refused else made


def _store_key(store, n: int, q: int, records: bool | str) -> tuple:
    """What the plan of an open store is kept under. A change in place raises the version."""
    return store, store.version, len(store.rows), len(store.pending), len(store.params), n, q, records


def _holds(program, store, key: tuple) -> bool:
    """Whether the plan that the program keeps for this open store is still right."""
    kept = program.__dict__["_forward_plan"]
    # A round more of a loop leaves the number of rows as it was, but then the store is folded again.
    if store.folded or kept[0][1:] != key[1:]:
        return False
    # The look for dicts waits for the second call, and is enough once, since the sizes are those of the first call.
    if not kept[2]:
        if store.odd or dict in map(type, store.params):
            return False
        program.__dict__["_forward_plan"] = kept[0], kept[1], True
    return True


def _kept_answer(program, circuits: list, n: int, q: int, records: bool | str, found: int | None) -> ForwardPlan | _Refused:
    store = operations_of(circuits[0]) if len(circuits) == 1 else None
    kept = kept_by(program, "_forward_plan")
    # Other circuits than open stores without tables or arrays are compared with a copy of what the plan was made from. The
    # copy takes about as long as the plan, so the first call leaves only a note that there was one.
    copied = "copy", n, q, records
    noted = kept is not None and kept[0] == copied
    plan = copy_of = None
    if type(store) is _OperationStore and not store.closed and not noted:
        # Rows are only added to an open store. Its owner can change a dict of a noise table, and any dict of params that
        # somebody has asked for. The store makes those when it is asked and adds them to its params.
        # The sizes are read before the plan is made, so that what another thread adds meanwhile is seen by the next call.
        if store.pending or store.folded or store.unread is not None:
            store._packed()
        key = _store_key(store, n, q, records)
        again = kept is not None and kept[0][0] is store and kept[0][1:] == key[1:]
        if again and _holds(program, store, key):
            return kept[1]
        plan = plan_of(circuits, n, q, records=records, found=found) or _Refused()
        # The reader stopped somewhere, or it asked for the params of a detector, which makes a dict of them.
        some = type(plan) is _Refused or plan.odd or plan.constants
        can_change = _params_can_change(store) if some else plan.can_change
        if not can_change and not again and not store.closed:
            program.__dict__["_forward_plan"] = key, plan, False
            return plan
    elif noted:
        if kept[1] is not None and kept[2].same_circuits(circuits):
            return kept[1]
        copy_of = _snapshot(circuits)
        plan = plan_of(circuits, n, q, records=records, found=found) or _Refused()
    else:
        plan = plan_of(circuits, n, q, records=records, found=found) or _Refused()
    program.__dict__["_forward_plan"] = copied, None if copy_of is None else plan, copy_of
    return plan
