"""
Decisions whose law is no uniform law on a coset, for `sdim.port`, `sdim.attempts`, carried states and `IF` blocks
(sections 24.8 and 25.5 of `MAGIC.md`).

`decision_model` refuses such a decision, since the law of the records then has no short form. The state engine
draws it. The totals (F, T) of a shot depend on its faults alone, so the groups, the proof of the attempts and the
plan structure are those of any other circuit. One walk over the noise gates gives both, the digits that the engine
reads and the totals.
"""

from __future__ import annotations

import copy
import operator

import numpy as np

from ._gc import while_paused
from ._locks import alone_under_lock, under_lock
from ._magic_engine import _SHOTS, StateSampler, _room, _run, _samplers

#: The refusals of `decision_model` that these decisions go around.
CODES = ("QUBIT_ROTATED_DECISION", "BORN_DECISION")

_CHUNK = 16     # blocks per task of the record route


def port_decisions(circuit, merge: bool, decisions=None, ports: tuple = ()):
    """
    `decision_model(circuit, decisions, merge=merge)`, or a `BornDecisions` where it refuses a decision for its law.

    `ports` are `N1` gates of the circuit that take a frame, as for `_magic_decisions._decision_model`.
    """
    from ._magic_decisions import _decision_model
    from .magic import MagicCircuitError

    decisions = None if decisions is None else tuple(decisions)
    try:
        return while_paused(_decision_model, circuit, decisions, merge, ports)
    except MagicCircuitError as error:
        if error.code not in CODES:
            raise
        refused = error.with_traceback(None)
    return BornDecisions(circuit, merge, refused, decisions, ports)


def _owners(ptr) -> np.ndarray:
    """The column of every entry of a matrix in CSC form."""
    return np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))


def _by_column(column, row, value, count: int) -> tuple:
    """(ptr, row, value) in CSC form of a list of entries."""
    order = np.argsort(column, kind="stable")
    ptr = np.concatenate(([0], np.cumsum(np.bincount(column, minlength=count))))
    return ptr.astype(np.int64), np.asarray(row)[order].astype(np.int64), np.asarray(value)[order].astype(np.int64)


def _entries(rows, q: int) -> tuple:
    """(shot, row, value) of every value that is not 0 in the rows of whole blocks, as `FaultWalk.blocks` writes them."""
    if q != 2:
        block, row, shot = np.nonzero(rows)
        return block * _SHOTS + shot, row, rows[block, row, shot].astype(np.int64)
    block, row, word = np.nonzero(rows)
    bits = np.unpackbits(rows[block, row, word].astype("<u8").view(np.uint8).reshape(-1, 8), axis=1, bitorder="little")
    entry, bit = np.nonzero(bits)
    return block[entry] * _SHOTS + 64 * word[entry] + bit, row[entry], np.ones(len(entry), dtype=np.int64)


class JoinedState:
    """
    A circuit whose shots the state engine draws because `decision_model` refuses it.

    Attributes:
        dimension, num_detectors, num_observables, num_decisions, expressions: As in `DecisionModel`.
        num_ports (int): The coordinates of a frame, 2 per port.
        width (int): The most open qudits of the state of one shot.
        refused (MagicCircuitError): Why there is no `DecisionModel`.
    """

    def __init__(self, circuit, refused, decisions=None, ports: tuple = (), reference=None):
        """`reference` holds the noiseless values of the detectors and observables, if they are at hand and are fixed."""
        from ._magic_decisions import _decision_expressions

        plain, exprs = _decision_expressions(circuit, decisions)
        places = {id(op): i for i, op in enumerate(plain.operations)} if ports else {}
        self._sampler = StateSampler(plain, 0, decisions=exprs, strict=reference is None, _reference=reference,
                                     _ports=[(places[id(op)], op.qudit_index) for op in ports])
        self.expressions, self.refused, self.num_ports = exprs, refused, 2 * len(ports)
        self.dimension, self.num_decisions, self.width = int(plain.dimension), len(exprs), self._sampler.width
        self.num_detectors, self.num_observables = self._sampler.num_detectors, self._sampler.num_observables

    def compile_sampler(self, seed=None, dtype=np.int64) -> StateSampler:
        """A sampler from the start of the stream of a seed. `sample(shots)` gives (detectors, observables, decisions)."""
        from . import dem

        # The samplers of one model share its engine, and the lock with it.
        out = copy.copy(self._sampler)
        out._write_as(dtype)
        out._stream = dem._BlockStream(seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed))
        out._next, out._block = 0, None
        _samplers.add(out)
        return out


class BornDecisions(JoinedState):
    """
    What the port reads of a `DecisionModel`, for a circuit that `decision_model` refuses.

    Attributes:
        model (MagicModel): The model with the decisions as more observables. Its rows are right for all of them, its
            `law` is not.
        classes (list): "deterministic", "coin" or "born" per decision. Without the "born" ones the others have the
            joint law that `decision_model` gives.
        reference (np.ndarray), coin_rows (list): As in `DecisionModel`, and 0 and {} for a "born" decision.
        The others are those of `JoinedState`.
    """

    def __init__(self, circuit, merge: bool, refused, decisions=None, ports: tuple = ()):
        from ._magic_decisions import _decision_expressions, _with_targets
        from .magic import MagicCircuitError, _analyze, _build_model, decision_model

        def build():
            plain, exprs = _decision_expressions(circuit, decisions)
            an, self._faults = _analyze(_with_targets(plain, exprs), True, check=False, noise=True)
            self.model = _build_model(an, self._faults, merge)
            return plain, exprs, an

        plain, exprs, an = while_paused(build)
        self.classes = ["born"] * len(exprs)
        self.reference, self.coin_rows = np.zeros(len(exprs), dtype=np.int64), [{} for _ in exprs]
        left, error = list(range(len(exprs))), refused
        while left:
            named = {int(name[1:]) for name in error.targets}
            left = [k for i, k in enumerate(left) if i not in named] if named else []
            try:
                rest = decision_model(plain, [exprs[k] for k in left], merge=merge)
            except MagicCircuitError as again:
                if again.code not in CODES:
                    raise
                error = again
                continue
            for i, k in enumerate(left):
                self.classes[k], self.reference[k], self.coin_rows[k] = rest.classes[i], rest.reference[i], rest.coin_rows[i]
            break
        super().__init__(circuit, refused, decisions, ports, an.reference[:int(an.num_targets) - len(exprs)])

    def _law(self, F: dict, chain: dict):
        raise ValueError("this segment has a decision of the kind 'born' (Segment.decision_table), and with it the shots of "
                         "a group have no law that is uniform on a coset, so there is no CosetLaw and there are no coins of it")

    def columns(self, output=None) -> tuple:
        """
        The totals as rows over the unit faults, (number of rows, ptr, row, value) as `FaultWalk` takes them.

        Row t is target t, with the reads of the register of an `OutputTable` after the records, and the chain totals
        of the axes follow.
        """
        _, ptr, row, value, shift = self._faults
        if output is None:
            size = int(self.model._axes.num_targets) + int(self.model._axes.num_axes)
            keep = ~np.repeat(np.asarray(shift, dtype=bool), np.diff(ptr))
            unit, row, value = _owners(ptr)[keep], np.asarray(row)[keep], np.asarray(value)[keep]
        else:
            unit, row, value, size = output.fault_entries()
        return size, *_by_column(unit, row, np.asarray(value, dtype=np.int64) % self.dimension, len(ptr) - 1)

    def record_walk(self, output=None) -> tuple:
        """
        (walk, rows of the engine, rows of the totals): one walk that writes the digits of the engine and then `columns`.

        The walk is None for a circuit without noise.
        """
        size, *second = self.columns(output)
        if self._sampler._walk is None:
            return None, 0, size
        held, *first = self._sampler._engine.fault_columns()
        entries = [np.concatenate(pair) for pair in ((_owners(first[0]), _owners(second[0])), (first[1], second[1] + held),
                                                     (first[2], second[2]))]
        return self._sampler._walk_over((held + size, *_by_column(*entries, len(first[0]) - 1))), held, size

    def record(self, shots: int, seed, walk: tuple) -> tuple:
        """
        The shots of `compile_sampler(seed)` with their totals: (values, ptr, key, val).

        values is int64[shots, targets], and (ptr, key, val) is CSR over the shots with the rows of `columns` as keys.
        `walk` is what `record_walk` returns.
        """
        from . import dem

        walk, held, size = walk
        sampler = self.compile_sampler(seed)
        engine, q = sampler._engine, self.dimension
        kind = np.uint8 if q == 2 else np.uint32
        det = np.empty((shots, self.num_detectors), dtype=kind)
        rest = np.empty((shots, self.num_observables + self.num_decisions), dtype=kind)
        blocks = -(-shots // _SHOTS)
        found = [(np.zeros(0, np.int64),) * 3] * -(-blocks // _CHUNK)
        if blocks:
            states = np.ascontiguousarray(sampler._stream.states(0, blocks))
            threads = dem._thread_count() if blocks > 4 else 1
            threads, keep, tight = _room(q, sampler.width, blocks, threads, sampler._limit, sampler._clean)

            def task(i):
                a, b = i * _CHUNK, min((i + 1) * _CHUNK, blocks)
                at, end = a * _SHOTS, min(b * _SHOTS, shots)
                after, faults = states[a:b], None
                if walk is not None:
                    after = np.empty((b - a, 4), dtype=np.uint64)
                    shape = (4, np.uint64) if q == 2 else (_SHOTS, np.uint32)
                    rows = np.empty((b - a, held + size, shape[0]), dtype=shape[1])
                    walk.blocks(states[a:b], rows, after)
                    faults = np.ascontiguousarray(rows[:, :held])
                    shot, key, value = _entries(rows[:, held:], q)
                    inside = shot < end - at
                    found[i] = shot[inside] + at, key[inside], value[inside]
                engine.rows(after, 0, end - at, faults, det[at:end], keep, tight, rest[at:end])

            under_lock(sampler._lock, _run, task, len(found), threads, getattr(engine, "stop", None))
        shot, key, value = (np.concatenate([part[i] for part in found] or [np.zeros(0, np.int64)]) for i in range(3))
        order = np.argsort(shot * size + key, kind="stable")
        ptr = np.concatenate(([0], np.cumsum(np.bincount(shot, minlength=shots)))).astype(np.int64)
        return np.concatenate((det, rest), axis=1).astype(np.int64), ptr, key[order], value[order]


class DrawnSampler:
    """
    What `compile_sampler_from_carried_state` and a `PartitionedSampler` give for a circuit that `decision_model` refuses:
    the calls of a `DecisionSampler`, with the shots of the state engine.

    A seed gives the same rows however the shots are split between calls and whatever the number of threads. Every frame
    is served, also one that does not commute with gates that merge across a port. No short law stands behind a shot, so
    `return_fired` and `return_coins` raise a ValueError.
    """

    _lock = None        # shared by all patterns when this belongs to a PartitionedSampler

    def __init__(self, model: JoinedState, seed=None, dtype=np.int64):
        self._model, self._sampler = model, model.compile_sampler(seed, dtype)

    def __reduce_ex__(self, protocol):
        raise TypeError("a DrawnSampler cannot be copied or pickled, since the copy would return the same rows as the original")

    @property
    def num_detectors(self) -> int:
        return self._model.num_detectors

    @property
    def num_observables(self) -> int:
        return self._model.num_observables

    @property
    def num_decisions(self) -> int:
        return self._model.num_decisions

    def _place(self) -> tuple:
        """Where the stream is."""
        return self._sampler._next, self._sampler._block

    def _go_to(self, place: tuple) -> None:
        """Back to a `_place`."""
        self._sampler._next, self._sampler._block = place

    def sample(self, shots: int, input_frame=None, *, return_fired: bool = False, return_coins: bool = False) -> tuple:
        """The next `shots` shots as (detectors, observables, decisions), see `DecisionSampler.sample`."""
        if self._lock is not None:
            return alone_under_lock(self._lock, self._sample, shots, input_frame, return_fired, return_coins)
        return self._sample(shots, input_frame, return_fired, return_coins)

    def _sample(self, shots: int, input_frame, return_fired: bool, return_coins: bool):
        from ._magic_decisions import _read_frame

        if return_fired or return_coins:
            raise ValueError("return_fired and return_coins need a model of the circuit, and there is none: "
                             f"{self._model.refused}")
        frame = None
        if input_frame is not None:
            shots = operator.index(shots)
            frame = _read_frame(input_frame, shots, self._model.num_ports, self._model.dimension)
        return self._sampler.sample(shots, _frame=frame)
