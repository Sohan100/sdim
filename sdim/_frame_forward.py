"""
The forward frame sampler: detector samples of a circuit from the draws of `docs/frame-events.md`, gate by gate.

`plan_of` reads the circuits once and looks at nothing backwards, so the first shot is ready at once. The native class
FrameForward (native/src/frame_forward.cpp) reads the arrays of a circuit and runs the shots. Python reads what it leaves,
which is loops, unusual rows and several circuits. Without the extension `sdim._frame_forward_kernel` runs the shots, and
gives the same rows.
"""

from __future__ import annotations

import threading
from fractions import Fraction
from functools import lru_cache
from math import lcm
from typing import NamedTuple

import numpy as np

from . import _backend
from . import _frame_draws as rules
from . import _poisson_plan as events
from ._poisson_rates import RATE_BITS, neg_log_ratio, subgroup_rate
from ._poisson_tables import choice_table, count_table
from .circuit import _OperationStore

_N2 = 18
_MUL = 22
_DETECTOR, _OBSERVABLE = 19, 20
# A thread is worth it for this many ns of work. A gate or a record takes about _GATE_NS for 64 shots.
_THREAD_NS = 200_000
_GATE_NS = 4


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


def _first_rate(s: Fraction) -> int | None:
    """The rate of first events of total probability s, None for s of 1 or more."""
    return neg_log_ratio(s.denominator - s.numerator, s.denominator) if s < 1 else None


@lru_cache(maxsize=4096)
def _uniform_kind(channel: str, p: float, q: int) -> Kind | None:
    form, rank = {"f": (rules.FLIP, 1), "p": (rules.PHASE, 1), "d": (rules.ONE, 2), "2": (rules.TWO, 4)}[channel]
    if p <= 0:
        return None
    exact = Fraction(min(p, 2.0) if p == p else 2.0) / (1 - Fraction(1, q ** rank))
    pi = exact.numerator / exact.denominator        # rounded to the nearest binary64 number
    if pi > 1:
        return Kind(rules.FIRST + 1 + rank, _first_rate(Fraction(p)) if p < 1 else None, rank, channel == "p")
    rate = subgroup_rate(pi)
    if rate is not None and rank == 1:
        rate = rate // 2 if q == 2 else rate * (q - 1) // q
    return None if rate == 0 else Kind(form, rate, rank, channel == "p")


def _table_kind(params: dict, two: bool, q: int) -> Kind | None:
    from .pauli_channel import pauli_table_sampler

    stars = False
    total = Fraction(1)
    if params.get("pauli_probs") is not None:
        table = pauli_table_sampler(params["pauli_probs"], q, 1 + two)
        stars = bool(table.uniform)
        rows = [tuple(row) + (0,) * (0 if two else 2) for row in table.exponents.tolist()]
        weights = [Fraction(float(p)) for p in table.probabilities]
    else:
        from .program import _prob_dist_cdf
        _prob_dist_cdf(params["prob_dist"], q)      # checks the distribution
        rows = [(i // q ** 3, i // q ** 2 % q, i // q % q, i % q) for i in range(1, q ** 4)]
        weights = [Fraction(float(p)) for p in params["prob_dist"]]
        total = sum(weights)
        weights = weights[1:]
    kept = [(row, w) for row, w in zip(rows, weights, strict=True) if w]
    if not kept:
        return None
    rate = _first_rate(sum(w for _, w in kept) / total)
    if rate == 0:
        return None
    scale = lcm(*(w.denominator for _, w in kept))
    words = 1 + (max(sum(map(bool, row)) for row, _ in kept) if stars and q > 2 else 0)
    return Kind(rules.FIRST + words, rate, 0, False, stars and q > 2, tuple(row for row, _ in kept),
                tuple(int(w * scale) for _, w in kept))


def kind_of(params: dict, two: bool, q: int) -> Kind | None:
    """
    What a noise gate with these params draws, None if it never fires.

    Raises:
        ValueError: If a table is not valid.
    """
    if params.get("pauli_probs") is not None or (two and params.get("prob_dist") is not None):
        return _table_kind(params, two, q)
    return _uniform_kind("2" if two else params["noise_channel"], float(params["prob"]), q)


@lru_cache(maxsize=256)
def _choice_cells(weights: tuple) -> tuple:
    table = choice_table(list(weights))
    return table.bits, np.stack((table.threshold, table.alias.astype(np.uint64)), axis=1).reshape(-1)


@lru_cache(maxsize=1024)
def _counts(mean: int):
    return count_table(mean)


def _counter(means: list):
    """The function that gives the number of candidates of a block for the first word of its stream."""
    def count(block: int, word: int) -> int:
        table = _counts(means[block])
        return table.first + int(np.searchsorted(table.thresholds, np.uint64(word), side="right"))
    return count


class _Kinds:
    """The kinds of a circuit, numbered as they come up. The native reader calls `store_row` for each new parameter."""

    def __init__(self, q: int):
        self.q = q
        self.kinds: list = []
        self.groups: list = []          # (form, class) of each group
        self.group: dict = {}
        self.known: dict = {}
        self.of_kind: list = []         # the group of each kind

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
        if type(value) is dict:
            return value
        keys = head[4]
        return dict(zip(keys, value)) if type(value) is tuple else {keys[0]: value} if keys else {}

    def store_row(self, head: tuple, value, gate: int):
        return self.add(kind_of(self.params(head, value), gate == _N2, self.q))

    def store_factor(self, head: tuple, value) -> tuple:
        return self.factor(self.params(head, value))

    def factor(self, params: dict) -> tuple:
        a = int(params["a"]) % self.q
        return a, pow(a, -1, self.q)


class ForwardPlan:
    """
    A circuit ready for its shots. It never changes, so threads can share it.

    Attributes:
        q (int): The dimension.
        shots (int): The shots of a tile.
        widths (tuple): The numbers of detectors and observables.
        records (int): The M, M_X and RESET operations.
    """

    def __init__(self, n: int, q: int, native, arrays, kinds: _Kinds, counts: list):
        self.n, self.q, self.native, self.arrays = n, q, native, arrays
        total = sum(count * (1 << RATE_BITS if kind.rate is None else kind.rate)
                    for count, kind in zip(counts, kinds.kinds))
        self.shots = shots = rules.tile_shots(total, RATE_BITS)
        per_word = events.values_per_word(q)
        in_group: list = [[] for _ in kinds.groups]
        for k, (kind, count) in enumerate(zip(kinds.kinds, counts)):
            if count:
                in_group[kinds.of_kind[k]].append((k, kind, count))
        keep: list = [None] * len(counts)
        blocks, self.means = [], []
        for group in sorted(range(len(in_group)), key=kinds.groups.__getitem__):
            members = in_group[group]
            if not members:
                continue
            form = kinds.groups[group][0]
            size = sum(count for _, _, count in members)
            if form >= rules.FIRST:
                words = form - rules.FIRST
            elif q == 2:
                words = 0
            else:
                words = -(-members[0][1].rank // per_word)
            if members[0][1].rate is None:
                blocks += [(form, words, group, i, 1, True, True, 0.0) for i in range(size)]
                self.means += [0] * size
                continue
            largest = max(kind.rate for _, kind, _ in members)
            for k, kind, _ in members:
                if kind.rate != largest:
                    keep[k] = (kind.rate << 64) // largest
            equal = all(keep[k] is None for k, _, _ in members)
            step = rules.block_sources(largest, shots, RATE_BITS)
            for i in range(0, size, step):
                count = min(step, size - i)
                mean = shots * count * largest
                blocks.append((form, words, group, i, count, False, equal, mean / (1 << RATE_BITS)))
                self.means.append(mean)
        cells, choices, table = [], [], []
        n_cells = n_choices = 0
        for kind, limit in zip(kinds.kinds, keep):
            row = limit, kind.rank if kind.form >= rules.FIRST else 0, kind.phase, kind.stars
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
        self.cells = np.concatenate(cells) if cells else np.empty(0, dtype=np.uint64)
        self.choices = np.concatenate(choices) if choices else np.empty(0, dtype=np.int64)
        self.fill_width = 1 if q == 2 else rules.fill_words(per_word)
        self.per_word = per_word
        self.blocks, self.kinds = blocks, table
        self.expected = total / (1 << RATE_BITS)
        if native is not None:
            native.finish(shots, self.fill_width, per_word, blocks, table, self.cells, self.choices,
                          _counter(self.means))
            self.records, self.widths = native.records(), native.widths()
        else:
            codes = arrays[0].reshape(-1, 3)[:, 0]
            self.records = int(((codes >= 14) & (codes <= 16)).sum())
            self.widths = arrays[6], len(arrays[3]) - 1 - arrays[6]

    @property
    def pairs(self) -> int:
        """The pair numbers of a tile."""
        return len(self.blocks) - (-(self.n + self.records) // rules.FILL_BLOCK)



def _native_class():
    native = _backend._native()
    return None if native is None else getattr(native, "FrameForward", None)


def plan_of(circuits: list, n: int, q: int, use_native: bool = True) -> ForwardPlan | None:
    """
    The plan of circuits run one after the other on n qudits, or None if a detector is not a linear sum of records
    or q is 2**31 or more. The record references must have been checked, but for what `plan_of` can read natively,
    which it checks itself.

    Raises:
        ValueError: If a noise table is not valid.
    """
    if not 2 <= q < 1 << 31:
        return None
    native = _native_class() if use_native else None
    kinds = _Kinds(q)
    if native is not None and len(circuits) == 1 and circuits[0].dimension == q:
        # The store itself: compile_operations would first make a dict for each call.
        store = circuits[0].__dict__.get("operations")
        if type(store) is _OperationStore and not store.closed:
            made = native(n, q)
            with store:
                store._packed()
                good = made.read(store, kinds.store_row, kinds.store_factor)
            if good:
                return ForwardPlan(n, q, made, None, kinds, made.counts(len(kinds.kinds)))
            kinds = _Kinds(q)
    arrays = _read_operations(circuits, n, q, kinds)
    if arrays is None:
        return None
    *arrays, detectors = arrays
    if native is not None:
        made = native(n, q)
        made.load(*arrays, detectors)
        return ForwardPlan(n, q, made, None, kinds, made.counts(len(kinds.kinds)))
    counts = np.bincount(arrays[2][4::5], minlength=len(kinds.kinds)).tolist()
    return ForwardPlan(n, q, None, (*arrays, detectors), kinds, counts)


def _read_operations(circuits: list, n: int, q: int, kinds: _Kinds):
    """The arrays of FrameForward.load, from the operations one by one, or None (see plan_of)."""
    from .program import _cached_linear_form, _resolve_record_references

    gates, factors, sites = [], [], []
    columns: tuple = ([], [])
    measured: list = []
    records = 0
    for circuit in circuits:
        for op in circuit.operations:
            g, a, b = op.gate_id, op.qudit_index, op.target_index
            if g in (_DETECTOR, _OBSERVABLE):
                source, used = _resolve_record_references(op.params["expr"], len(measured), "DETECTOR")
                form = _cached_linear_form(source, q)
                if form is None:
                    return None
                columns[g == _OBSERVABLE].append([(measured[used[j]], c) for j, c in form[1].items()])
            elif g in (17, _N2):
                made = kinds.add(kind_of(op.params, g == _N2, q))
                if made is not None:
                    sites += made[0], len(gates) // 3, a % n, b % n if g == _N2 else 0, made[1]
            elif 1 <= g <= 16 or g == _MUL:
                second = b % n if 9 <= g <= 13 else 0
                if g == _MUL:
                    second = len(factors) // 2
                    factors += kinds.factor(op.params)
                gates += g, a % n, second
                if g >= 14 and g != _MUL:
                    if g != 16:
                        measured.append(records)
                    records += 1
            elif g not in (0, 21):
                return None
    ends, rows, coefs = [0], [], []
    for column in columns[0] + columns[1]:
        rows += [j for j, _ in column]
        coefs += [c for _, c in column]
        ends.append(len(rows))
    return (*(np.array(part, dtype=np.int64) for part in (gates, factors, sites, ends, rows, coefs)), len(columns[0]))


class ForwardShots:
    """The shots of a plan and a seed, in order, as a source of `sdim.program._ArraySampler`."""

    def __init__(self, plan: ForwardPlan, seed, shots: int, isa: str | None = None):
        from .dem import _stream_key

        self.plan, self.shots, self.dimension = plan, shots, plan.q
        native = _backend._native()
        key = native.seed_stream_key(seed) if native is not None and type(seed) is int else None
        start, gamma = _stream_key(seed) if key is None else key
        self.key = int(start), int(gamma)
        self.position = 0
        # Rows do not depend on where a call begins, but whole runs cost less.
        self.alignment = max(plan.shots, 512)
        self.piece = 1 << 62
        self.isa = isa or _backend.native_isa()
        self._lock = threading.Lock()
        if (shots // plan.shots + 1) * max(1, plan.pairs) > events.MAX_PAIRS:
            raise ValueError("the stream of this seed has no more shots")

    def next(self, count: int) -> tuple:
        with self._lock:
            first = self.position
            self.position += count
        return first, count

    def fill(self, records: tuple, outs, packed: bool, threads: int | None = None) -> None:
        """Writes the rows of the shots (first, count) to the arrays of the detectors and the observables."""
        first, count = records
        plan = self.plan
        if plan.native is None:
            from ._frame_forward_kernel import rows

            det, obs = rows(plan, self.key, first, count)
            for out, part in zip(outs, (det, obs)):
                out[...] = np.packbits(part.astype(np.uint8), axis=1, bitorder="little") if packed else part
            return
        det, obs = outs

        def task(lo, hi):
            plan.native.sample(*self.key, first + lo, hi - lo, det[lo:hi], obs[lo:hi], packed, self.isa)

        size = self.alignment
        parts = 1
        if count > size:
            from ._lazy_jit import thread_count

            work = count / 64 * _GATE_NS * (plan.records + sum(plan.widths)) + 20 * count * plan.expected
            threads = min(thread_count() if threads is None else threads, max(1, int(work / _THREAD_NS)))
            parts = 1 if threads <= 1 else min(4 * threads, -(-count // size))
        if parts == 1:
            task(0, count)
            return
        from .dem import _run_tasks

        # The parts meet at multiples of `size` in the stream.
        groups = -(-(first % size + count) // size)
        edges = [min(count, max(0, groups * i // parts * size - first % size)) for i in range(parts + 1)]
        edges[-1] = count
        _run_tasks(lambda i: task(edges[i], edges[i + 1]) if edges[i] < edges[i + 1] else None, parts, threads)
