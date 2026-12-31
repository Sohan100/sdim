"""
Stim text of a circuit with its loops as `REPEAT` blocks.

`to_stim_loops(circuit)` writes what `sdim.stim_io.to_stim(circuit)` writes, with one block for each loop
that the circuit keeps, so the text doesn't grow with the number of rounds.
"""
from __future__ import annotations

import re

import numpy as np

from ._observable_sums import one_added_up

_SUM = re.compile(r"\s*rec\[\s*-?\d+\s*\](\s*\+\s*rec\[\s*-?\d+\s*\])*\s*")
_RECORD = re.compile(r"rec\[\s*(-?\d+)\s*\]")


class _Flat(Exception):
    """The circuit has to be written out."""


class _Writer:
    def __init__(self, circuit, store, rows):
        self.circuit, self.store = circuit, store
        self.gates, self.kinds, self.slots = rows["gate"].tolist(), rows["kind"].tolist(), rows["param"].tolist()
        self.ends, self.bodies = rows["end"].tolist(), rows["body"].tolist()
        self.terms = np.frombuffer(bytes(store.terms), dtype=np.int64).reshape(-1, 2).tolist()
        self.term_ends = np.frombuffer(bytes(store.term_ends), dtype=np.int64).tolist()
        self.records = 0
        self.observables = []

    def run(self, start, stop, depth, shared):
        """The lines of the rows start to stop."""
        from .circuit import _LOOP_GATE, _SHARED_ROUNDS
        lines, begin, row = [], start, start
        while row < stop:
            gate = self.gates[row]
            if gate not in (_LOOP_GATE, 19, 20, 33, 35, 40):
                if gate == 14 or gate == 15:
                    self.records += self.ends[row] - (self.ends[row - 1] if row else 0)
                row += 1
                continue
            lines += self.plain(begin, row, depth)
            if gate == _LOOP_GATE:
                after = row + 1 + self.bodies[row]
                times = self.slots[row]
                before = self.records
                inside = self.run(row + 1, after, depth + 1, shared or self.kinds[row] & _SHARED_ROUNDS != 0)
                self.records = before + times * (self.records - before)
                if inside and times:
                    lines += ["    " * depth + f"REPEAT {times} {{", *inside, "    " * depth + "}"]
                begin = row = after
                continue
            if gate == 19:
                targets = "".join(f" rec[{k}]" for k in self.lookbacks(row, depth, shared))
                lines.append("    " * depth + "DETECTOR" + targets)
            elif gate == 20 and not depth:
                self.observables.append([k + self.records for k in self.lookbacks(row, depth, shared)])
            else:
                raise _Flat         # an observable of a loop, or a gate that reads one record
            row += 1
            begin = row
        return lines + self.plain(begin, stop, depth)

    def plain(self, start, stop, depth):
        """The lines of rows that read no record, as to_stim writes them."""
        from .circuit import Circuit
        from .stim_io import to_stim
        if start == stop:
            return []
        part = Circuit(self.circuit.num_qudits, 2)
        part.operations = self.store._slice(start, stop).instructions()
        return ["    " * depth + line for line in to_stim(part).splitlines() if line]

    def lookbacks(self, row, depth, shared):
        """The records of a detector or observable with an odd coefficient, counted back from here."""
        if row in self.store.odd:
            raise _Flat
        slot = self.slots[row]
        if slot <= -2:
            # Left to to_stim, which checks each lookback against the start of its own circuit.
            if shared:
                raise _Flat
            block = -2 - slot
            pairs = self.terms[self.term_ends[block - 1] if block else 0:self.term_ends[block]]
        else:
            params = self.store._params(row)
            text = params.get("expr", "0")
            if type(text) is not str or len(params) > 1:
                raise _Flat
            if text.strip() == "0":
                return []
            if not _SUM.fullmatch(text):
                raise _Flat
            pairs = [(int(k), 1) for k in _RECORD.findall(text)]
        odd = {}
        for k, coefficient in pairs:
            if k >= 0:
                if depth:
                    raise _Flat
                k -= self.records
            if k >= 0:
                raise _Flat
            odd[k] = odd.get(k, 0) + coefficient
        return sorted(k for k, coefficient in odd.items() if coefficient % 2)


def to_stim_loops(circuit) -> str:
    """
    The text of `to_stim(circuit)`, a circuit at q = 2, with the loops that the circuit keeps as `REPEAT` blocks.
    Reading it gives the same instructions.  A loop whose text is not the same in each round is written out.  It
    is the text of `to_stim` when the circuit's list of instructions has been made.
    """
    circuit = one_added_up(circuit, places=False)
    from . import _ancilla, _tags, gatedata
    from ._observables import has_parts
    from .stim_io import _to_stim_native, to_stim
    if int(circuit.dimension) != 2:
        return to_stim(circuit)             # which raises
    if gatedata._TAGS and _tags.has_tags(circuit) or has_parts(circuit):
        return to_stim(circuit)
    ancilla = _ancilla.ancilla_of(circuit)
    written = _to_stim_native(circuit, None, ancilla, blocks=True)
    if written is not None:
        return written[0]
    if ancilla is not None:
        return to_stim(circuit)
    from .program import _under_circuit
    text = _under_circuit(circuit, _loop_text, circuit)
    return to_stim(circuit) if text is None else text


def _loop_text(circuit):
    from .circuit import _LOOP_GATE, _ROW_TYPE, _open_store
    store = _open_store(circuit)
    if store is not None:
        store = store.folded_store()
        rows = np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE)
        if not store.odd and not store.open_loops and (rows["gate"] == _LOOP_GATE).any():
            try:
                writer = _Writer(circuit, store, rows)
                lines = writer.run(0, len(rows), 0, False)
                for number, observable in enumerate(writer.observables):
                    targets = "".join(f" rec[{k - writer.records}]" for k in observable)
                    lines.append(f"OBSERVABLE_INCLUDE({number}){targets}")
                return "\n".join(lines) + "\n"
            except _Flat:
                pass
    return None
