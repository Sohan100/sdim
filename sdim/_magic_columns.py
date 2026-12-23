"""
The columns of the `PAULI_EXPECTATION` declarations in the line models (section 24.6 of `sdim/tableau/MAGIC.md`).

`PAULI_EXPECTATION(k) P rec[...]` declares a Pauli P, read on the state at the end of the circuit, times
the records of its frame. The line forms of `sdim.magic` (`pattern_lines`, `detector_error_model_text` and
the others) give each declaration a column after the O observables. These are xtim's columns and numbers.
Declaration i, counted from 0 as they stand in the circuit, is observable O + i. The index k names the
declaration and has no effect on its column, as in xtim. A dropped declaration keeps its number.

- A declaration with a fixed noiseless value is an ordinary observable of a copy of the circuit that
  measures P at the end.
- A declaration that is random whatever the records say, such as Z on |+>, has expectation 0. Its column holds
  the Paulis that the faults leave at the end of the circuit: the shift by which each one multiplies P.
- A declaration whose value is fixed by records that its frame leaves out has no column, since its noiseless
  value changes from shot to shot. It is dropped with a warning that names the records.
- A declaration that reads a rotated T axis is refused. A fault can change the size of its expectation,
  and a column holds a shift only.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np

from .circuit import Circuit, _OperationStore, _own_operations
from .magic import MagicCircuitError, _analyze, _build_model

__all__ = ["DemWarning"]


class DemWarning(UserWarning):
    """A detector error model left something out. The message says what, and how to keep it."""


class Columns(NamedTuple):
    """
    The model of the columns.

    Attributes:
        model (MagicModel): The model of the circuit, unmerged, with the columns as its last observables.
        columns (list): The observable index of each declaration, in circuit order.
        dropped (list): Pairs (i, reason) of the declarations without a column.
        empty (list): The observable indices of the dropped declarations.
    """
    model: object
    columns: list
    dropped: list
    empty: list


def declares_expectations(circuit: Circuit) -> bool:
    """Whether the circuit has a `PAULI_EXPECTATION`, read from the store of its operations while it has one."""
    store = circuit.__dict__.get("operations")
    if type(store) is _OperationStore:
        return (any(head[2] == "PAULI_EXPECTATION" for head in store.heads)
                or any(call[7] == "PAULI_EXPECTATION" for call in (*store.pending, *store.odd.values())))
    return any(op.name == "PAULI_EXPECTATION" for op in circuit.operations)


def _missing_frame(circuit: Circuit, declaration, analysis) -> dict | None:
    """The records {index: coefficient} that make the declaration's noiseless value fixed when added, or None."""
    from ._magic_expectations import _gadget
    from ._port_output import SignRule

    n_rec = sum(op.name in ("M", "M_X") for op in circuit.operations)
    if not n_rec:
        return None
    # With every record as a target, the rule for signs gives P as a combination of them. The records of
    # the frame are among them, so the frame does not matter here.
    try:
        rule = SignRule(circuit, [f"rec[{k}]" for k in range(n_rec)], declaration.pauli, analysis)
    except MagicCircuitError:
        return None
    found = rule.relation({})
    if found is None:
        return None
    d = circuit.dimension
    full = {t - rule.n_fixed: -c % d for t, c in found[1].items() if t >= rule.n_fixed and c % d}
    # The relation must hold for the declaration as well: measure P with this frame.
    copy = Circuit(circuit.num_qudits + 1, d)
    copy.operations.extend(_own_operations(circuit))
    _gadget(copy, circuit.num_qudits, declaration.pauli, d)
    copy.add_gate("LOGICAL_OBSERVABLE", expr=" + ".join([f"rec[{n_rec}]", *(f"{c}*rec[{k}]" for k, c in full.items())]))
    from ._magic_decisions import _random_targets

    return None if _random_targets(_analyze(copy, True, check=False))[-1] else full


def _frame_text(frame: dict, seen: int) -> str:
    parts = [(f"{c}*" if c != 1 else "") + (f"rec[{k - seen}]" if k < seen else f"rec[{k}]")
             for k, c in sorted(frame.items())]
    return " + ".join(parts)


def expectation_columns(circuit: Circuit) -> Columns:
    """The model of the circuit with one observable per `PAULI_EXPECTATION`, as the module docstring says."""
    from ._magic_expectations import ExpectationModel, _Declaration, _gadget, parse_pauli
    from ._magic_decisions import _absolute, _random_targets

    d, n = circuit.dimension, circuit.num_qudits
    plain = Circuit(n, d)
    found = []
    names = []
    seen = 0
    for op in circuit.operations:
        if op.name == "PAULI_EXPECTATION":
            k = int(op.params["index"])
            if k in names:
                raise ValueError(f"PAULI_EXPECTATION index {k} is declared twice")
            frame = op.params["expr"]
            names.append(k)
            found.append((_Declaration(parse_pauli(op.params["pauli"], d, n),
                                       _absolute(frame, seen, f"PAULI_EXPECTATION {k}") if frame else "", 0), seen))
            continue
        seen += op.name in ("M", "M_X")
        plain.operations.append(op)
    declarations = [declaration for declaration, _ in found]
    em = ExpectationModel(plain, declarations)
    dropped = []
    measured = []
    for i, k in enumerate(names):
        group, target = em._where[i]
        group = em._groups[group]
        if em.classes[i] == "deterministic":
            measured.append((0, i))
            continue
        frame = _missing_frame(plain, declarations[i], group.analysis)
        if frame is not None:
            text = _frame_text(frame, found[i][1])
            dropped.append((i, f"L{em.num_observables + i} (PAULI_EXPECTATION {k}): its noiseless value changes with the measurement outcomes. "
                            + (f"With the frame {text} it is the same in every shot" if frame else
                               "Without its frame it is the same in every shot")))
        elif group.entries[target]:
            raise MagicCircuitError(
                "ROTATED_EXPECTATION",
                f"PAULI_EXPECTATION {k} ({_product_text(declarations[i].pauli)}) is random without noise and reads a "
                "rotated T axis, so a fault can change the size of its expectation and not only its phase. A column "
                "of a detector error model holds a phase only. ExpectationModel.value gives the exact expectation at "
                "odd q, and include_expectations=False writes the model without these columns", targets=(f"E{k}",))
        else:
            measured.append((1, i))
    # The ones with a fixed value first: they commute, and a random one measured before them would disturb them.
    measured.sort()
    first = seen
    copy = Circuit(n + len(measured), d)
    copy.operations.extend(_own_operations(plain))
    expr = ["0"] * len(names)
    for j, (_, i) in enumerate(measured):
        _gadget(copy, n + j, declarations[i].pauli, d)
        frame = declarations[i].frame
        expr[i] = f"rec[{first + j}]" + (f" + {frame}" if frame else "")
    for text in expr:
        copy.add_gate("LOGICAL_OBSERVABLE", expr=text)
    analysis, faults = _analyze(copy, True, check=False, noise=True)
    start = int(analysis.num_targets) - len(names)
    random = {start + i for kind, i in measured if kind}
    if set(np.flatnonzero(_random_targets(analysis)).tolist()) - random:
        raise RuntimeError("the measurement of one PAULI_EXPECTATION disturbed another one")
    if random:
        # A fault that acts as another value of a gauge coin changes no law, and a model leaves it out. It
        # still multiplies P, so its row is kept where it reaches a random column.
        noise, row_ptr, row_target, row_value, shift = faults
        hit = np.isin(row_target, sorted(random))
        shift = np.array(shift, copy=True)
        shift[np.repeat(np.arange(len(row_ptr) - 1), np.diff(row_ptr))[hit]] = False
        faults = (noise, row_ptr, row_target, row_value, shift)
    model = _build_model(analysis, faults, False)
    return Columns(model, [em.num_observables + i for i in range(len(names))], dropped,
                   [em.num_observables + i for i, _ in dropped])


def _product_text(pauli: dict) -> str:
    parts = []
    for q, (x, z) in pauli.items():
        parts += [f"{name}{q}" + (f"^{v}" if v != 1 else "") for name, v in (("X", x), ("Z", z)) if v]
    return "*".join(parts)


def warn_dropped(dropped: list, stacklevel: int) -> None:
    """One `DemWarning` for the declarations without a column."""
    if dropped:
        warnings.warn("the detector error model has no column for these declarations. "
                      + ". ".join(reason for _, reason in dropped), DemWarning, stacklevel=stacklevel)
