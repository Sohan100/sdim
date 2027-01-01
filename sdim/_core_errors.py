"""
The error model of a circuit object (native/core-error-model.md), for tests, timings and
the decoders of shepherd that are made from a circuit (`shepherd.decoders._from_circuit`).
"""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from ._circuit_core import held_of
from .dem import (_CLASS_NAME_LIST, _LINEAR_SOURCE, _N1, _N1_TABLE, _N2, _N2_TABLE, _PROBE_COUNT, _PROBE_KIND_FLAT,
                  _PROBE_QUDIT_FLAT, DetectorErrorModel, _Compiled, _linear_terms, _ModelStore, _noise_rows, _padded_labels, _Unlabelled)
from .gatedata import _is_prime_dimension


def _one_observable_in_several_lines(circuit) -> bool:
    """
    Whether lines of the circuit share a Stim observable index, which makes them one observable.  The circuit object does not
    hold the index, so the walk would give each line a column of its own.  Without sdim._observable_sums no circuit has one.
    """
    try:
        from ._observable_sums import repeat
    except ImportError:
        return False
    return repeat([circuit])


def _text_terms(q: int, params):
    """
    (records needed, ((lookback, coefficient), ...)) of a detector's text that is a sum of records counted from its place,
    as `sdim.dem` reads it, or None. The object has no words for such a text where a record that it names cancels mod q.
    """
    expr = params.get("expr") if type(params) is dict else None
    if type(expr) is not str or _LINEAR_SOURCE.fullmatch(expr) is None:
        return None
    try:
        terms = _linear_terms(expr, q)
    except ValueError:      # a number with more digits than Python reads
        return None
    # The extension holds lookbacks in 32 bits. No circuit has 2**31 records, so `from_circuit` refuses such a text.
    if terms is None or not terms[1] or terms[0] >= 2 ** 31:
        return None
    needed, _, records, coefficients = terms
    return needed, tuple((record - needed, coefficient) for record, coefficient in zip(records, coefficients))


def _table_rows(core, objects, q: int):
    """
    The rows of `sdim.dem._noise_rows` for the noise gates with a table, read in one call so that equal tables are one
    PauliTable: ((slot, qudits, [(code, prob, pi, index of the table or -1)]) for each kind, the tables), or None where a
    table is not valid.
    """
    kinds = sorted(set(core.tables()))
    if not kinds:
        return [], []
    gates = [(SimpleNamespace(params=objects[slot], gate_id=_N1 if qudits == 1 else _N2, qudit_index=0,
                              target_index=1 if qudits == 2 else None), 0) for slot, qudits in kinds]
    try:
        _, _, _, _, _, codes, probs, pis, tables, gate_rows = _noise_rows(gates, q, 2)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return None
    rows, found = [(slot, qudits, []) for slot, qudits in kinds], []
    for code, prob, pi, table, gate in zip(codes, probs, pis, tables, gate_rows):
        index = -1
        if table is not None:
            index = next((i for i, known in enumerate(found) if known is table), len(found))
            if index == len(found):
                found.append(table)
        rows[gate][2].append((code, float(prob), float(pi), index))
    return rows, found


class LineBlock(NamedTuple):
    """`count` passes of the lines of `lines`, the detectors of pass p moved by p * shift."""
    count: int
    lines: DetectorErrorModel
    shift: int


class FoldedErrorModel:
    """
    The model that `DetectorErrorModel.from_circuit` gives, held as the walk over the circuit object left it: rounds of a
    loop that are alike are kept once, with their number and the shift of their detectors. `unroll` writes it out.

    What is kept are noise gates with the detectors and observables that each of their unit errors flips, not lines, which
    merge gates of different rounds.
    """

    def __init__(self, walk, q: int, objects: list, tables: list):
        self._walk, self._objects, self._tables = walk, objects, tables
        self.dimension = q

    @classmethod
    def from_circuit(cls, circuit, fold: bool = True) -> FoldedErrorModel | None:
        """The folded model of a circuit, or None for one that `DetectorErrorModel.from_circuit` has to read."""
        if _one_observable_in_several_lines(circuit):
            return None
        held = held_of(circuit)
        return None if held is None else cls.from_core(held.core, held.objects, fold)

    @classmethod
    def from_core(cls, core, objects=(), fold: bool = True, uncompared: int = 0) -> FoldedErrorModel | None:
        """
        The folded model of a circuit object with all its loops closed, or None for a circuit that `from_circuit` has to
        read: a dimension that isn't prime, a gate or a noise table that the walk doesn't know, and everything that
        `from_circuit` raises for. `objects` are `HeldCircuit.objects`. `fold=False` walks every round. `uncompared`
        is for tests: the parts of a state (StatePart of error_walk.hpp) that the search for alike rounds leaves out.
        """
        q = core.dimension
        if not _is_prime_dimension(q):
            return None
        objects = list(objects)
        read = _table_rows(core, objects, q)
        if read is None:
            return None
        table_rows, tables = read
        walk = core.error_walk(objects, partial(_text_terms, q), table_rows, _PROBE_COUNT, _PROBE_QUDIT_FLAT,
                               _PROBE_KIND_FLAT, fold, uncompared)
        return None if walk is None else cls(walk, q, objects, tables)

    @property
    def walked(self) -> int:
        """The noise gates that the walk went to."""
        return self._walk.walked()

    @property
    def blocks(self) -> tuple:
        """(passes, detectors in a pass, noise gates in a pass, inner blocks) of each block, in the order of the circuit."""
        return self._walk.blocks()

    @property
    def spans(self) -> tuple:
        """
        For each block, how many passes after its own a noise gate of a pass can reach with its detectors: from this many
        passes on (and at least one), the model of `with_passes` grows by the same lines with each pass. A block without
        detectors, whose pass in `blocks` has 0, has lines that don't repeat.
        """
        return self._walk.spans()

    @property
    def search_cost(self) -> tuple:
        """(maps, records and entries that the search for alike rounds read, rows and words that the walk went to)."""
        return self._walk.search_cost()

    @property
    def nbytes(self) -> int:
        """The memory of the folded walk, without the circuit and its tables."""
        return self._walk.nbytes()

    def unroll(self, merge: bool = True) -> DetectorErrorModel:
        """
        The written-out model. ValueError where it has more than 2**25 detectors and observables or 2**27 operations, for
        which `line_sections` holds it, or where `from_circuit` has to make it.
        """
        model = self._written(merge)
        if model is None:
            raise ValueError("the written-out model has more than 2**25 detectors and observables or 2**27 operations; "
                             "line_sections() holds it without writing it out")
        return model

    def with_passes(self, block: int, passes: int) -> DetectorErrorModel | None:
        """
        The model of the circuit with `passes` passes of block `block` of `line_sections`, its lines in the order of
        `from_circuit`, at a cost that grows with `passes` and not with the block's count. None where it is too large. For a
        block with detectors, from `spans[block]` passes on, one more pass adds one pass of lines and moves those behind (native/core-error-model.md);
        lines with only observables change their probability with every pass.
        """
        if not 0 <= block < len(self.blocks):
            raise IndexError(f"the model has {len(self.blocks)} blocks, not a block {block}")
        if passes < 1:
            raise ValueError("a block has at least one pass")
        return self._written(True, block, passes)

    def line_sections(self) -> tuple | None:
        """
        The lines of the model as (lines before, LineBlock, lines between, LineBlock, ..., lines behind), each a
        DetectorErrorModel with the detector numbers of the whole model, or None where that is too large. A LineBlock stands for its lines `count` times, the detectors of pass p moved by p * shift.
        Together they are the lines of `unroll()`, in another order.
        """
        found = self._sections()
        if found is None:
            return None
        detectors, observables, written, blocks, sections = found
        models = []
        for shift, model in sections:

            def moved(t):
                return t + shift if t < written else t - written + detectors

            store = model.__dict__["mechanisms"]
            # A store can't make the list of a model with targets from 2**26 on, so such a section is a list from here.
            if type(store) is _ModelStore and detectors + observables <= 2 ** 26:
                target = np.where(store.target < written, store.target + shift, store.target - written + detectors)
                model.mechanisms = _ModelStore(store.probability, store.first, store.offset, target, store.coefficient,
                                               store.sources)
            else:
                for mechanism in model.mechanisms:
                    mechanism.generators = [{moved(t): c for t, c in g.items()} for g in mechanism.generators]
            model.num_detectors = detectors
            model.detector_labels, model.observable_labels = _Unlabelled(detectors), _Unlabelled(observables)
            models.append(model)
        out = [models[0]]
        for b, (count, shift) in enumerate(blocks):
            out.append(LineBlock(count, models[2 * b + 1], shift))
            out.append(models[2 * b + 2])
        return tuple(out)

    def _sections(self) -> tuple | None:
        """
        (detectors, observables, written, ((passes, detectors in a pass) of each block), ((shift, lines) of each section)) or
        None, for `line_sections`. Here the detectors of the lines are below `written`, the observables follow them, and
        `shift` is still to be added to the detectors.
        """
        out = self._walk.sections(_CLASS_NAME_LIST)
        if out is None:
            return None
        detectors, observables, written, blocks, sections, any_table = out
        return detectors, observables, written, blocks, [
            (shift, self._model(columns, any_table, True, written, observables, [], [])) for shift, columns in sections]

    def _written(self, merge: bool, block: int = -1, passes: int = 0) -> DetectorErrorModel | None:
        out = self._walk.columns(self._objects, _CLASS_NAME_LIST, merge, block, passes)
        if out is None:
            return None
        detectors, observables, detector_labels, observable_labels, columns, any_table = out
        return self._model(columns, any_table, merge, detectors, observables, detector_labels, observable_labels)

    def _model(self, columns, any_table, merge, detectors, observables, detector_labels, observable_labels):
        q = self.dimension
        model = object.__new__(DetectorErrorModel)
        model.dimension = q
        if any_table:
            ir, codes, q0, q1, prob, pi, table_of, *responses = columns
            codes = codes.tolist()
            compiled = _Compiled(q, detectors, observables, detector_labels, observable_labels, ir.tolist(),
                                 [_N2 if code == 3 or code == _N2_TABLE or code > 8 else _N1 for code in codes], codes,
                                 [{0: "d", 1: "f", 2: "p"}.get(code, "") for code in codes], q0.tolist(), q1.tolist(),
                                 prob.tolist(), pi.tolist(), [None if i < 0 else self._tables[i] for i in table_of.tolist()],
                                 *responses)
            model.mechanisms = compiled.mechanisms(merge, True)
        else:
            model.mechanisms = _ModelStore.built(*columns)
        model.num_detectors, model.num_observables = detectors, observables
        model.detector_labels = _padded_labels(detector_labels, detectors) if detector_labels else _Unlabelled(detectors)
        model.observable_labels = (_padded_labels(observable_labels, observables) if observable_labels
                                   else _Unlabelled(observables))
        model.approximate = False
        return model


def error_model(core, objects=(), merge: bool = True, fold: bool = True, stats: dict | None = None) -> DetectorErrorModel | None:
    """
    `FoldedErrorModel.from_core(core, objects, fold).unroll(merge)`, or None where either gives None. `stats` gets "walked",
    the number of noise gates that the walk went to.
    """
    folded = FoldedErrorModel.from_core(core, objects, fold)
    if folded is None:
        return None
    if stats is not None:
        stats["walked"] = folded.walked
    return folded._written(merge)
