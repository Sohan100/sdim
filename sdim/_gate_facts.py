"""
What a program can ask about an sdim gate, at any prime q, as Stim's `GateData` answers for its gates.

None of this is public yet, see `docs/proposals/gate-and-target-data.md`.

`gate_facts(name, dimension)` gives a gate's order, inverse, symmetry and its action on X and Z.
`num_measurements` and `reference_values` answer two smaller questions about a circuit.

The images are of the single-qudit generators under U P U^dagger, written as `_pauli.Pauli` and
`CliffordTableau` of the analysis features write them: w^k times a product such as "X0*Z1^2", where
w = exp(2 pi i / q), W(x, z) = w^(x z / 2) X^x Z^z and "Y0" is W(1, 1).  At q = 2 a phase of 1 is
a leading "-".  Qudits 0 and 1 are the gate's first and second target.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ._observables import has_parts, lowered
from .gatedata import (OBSERVABLE_PART, OBSERVABLE_PART_ID, SWEEP, SWEEP_ID, GateData, _is_prime_dimension,
                       _non_clifford_gate_error)
from .program import Program, _linear_form
from ._observable_sums import one_added_up

__all__ = ["GateFacts", "gate_facts", "num_measurements", "reference_values"]

_INVERSES = {"I": "I", "X": "X_INV", "Z": "Z_INV", "H": "H_INV", "P": "P_INV", "CNOT": "CNOT_INV",
             "CZ": "CZ_INV", "SWAP": "SWAP", "T": "T_INV", "CS": "CS_INV", "TPP": "TPP_INV", "SPP": "SPP_INV"}
_INVERSES.update({inverse: name for name, inverse in list(_INVERSES.items())})
# H U H^dagger on every target, where that is again one sdim gate at every q.
_HADAMARD = {"I": "I", "X": "Z", "Z": "X_INV", "X_INV": "Z_INV", "Z_INV": "X", "H": "H", "H_INV": "H_INV",
             "SWAP": "SWAP"}
_UNITARY = frozenset(_INVERSES) | {"MUL", "CCZ", "CH"}
_RECORDS = frozenset({"M", "M_X"})  # what rec[...] counts
_COLUMNS = _RECORDS | {"RESET"}     # what sample_measurements has a column for
_NOISE = frozenset({"N1", "N2"})
_RELATIVE = re.compile(r"rec\s*\[\s*-\s*(\d+)\s*\]")


@dataclass(frozen=True)
class GateFacts:
    """
    Attributes:
        name (str): sdim's name of the gate.
        aliases (tuple[str]): The other names `Circuit.add_gate` takes.
        num_qudits (int or None): Qudits of one instruction, None when its parameters name them.
        is_unitary (bool): The gate is a unitary.
        produces_measurements (bool): One instruction adds one record that `rec[...]` counts.
        is_reset (bool): The gate leaves its qudit in |0>.
        is_noisy (bool): The gate is a noise channel.
        is_symmetric (bool or None): Swapping the two targets changes nothing.  None for gates on
            one qudit, and for N2, where it depends on the parameters.
        order (int or None): The least k > 0 with U^k = 1 up to a phase.  None where U depends on
            parameters or there is no U.
        inverse (str or None): The gate that undoes it, None where sdim has no one gate for it.
        hadamard_conjugated (str or None): The gate H U H^dagger, H on every target.
        x_images, z_images (tuple[str] or None): U X_i U^dagger and U Z_i U^dagger for each target i,
            None where U is not Clifford, depends on parameters, or does not exist.
    """

    name: str
    aliases: tuple
    num_qudits: int | None
    is_unitary: bool
    produces_measurements: bool
    is_reset: bool
    is_noisy: bool
    is_symmetric: bool | None
    order: int | None
    inverse: str | None
    hadamard_conjugated: str | None
    x_images: tuple | None
    z_images: tuple | None


def _images(name: str, q: int):
    """(x_images, z_images) of a Clifford gate with no parameters, else None."""
    def power(letter, qudit, k):
        return f"{letter}{qudit}" if k % q == 1 else f"{letter}{qudit}^{k % q}"

    def phased(k, product):
        k %= q
        if not k:
            return product
        return f"-{product}" if q == 2 else f"w^{k}*{product}"

    one = {
        "I": ("X0", "Z0"),
        "X": ("X0", phased(-1, "Z0")),
        "X_INV": ("X0", phased(1, "Z0")),
        "Z": (phased(1, "X0"), "Z0"),
        "Z_INV": (phased(-1, "X0"), "Z0"),
        "H": ("Z0", power("X", 0, -1)),
        "H_INV": (power("Z", 0, -1), "X0"),
        # P X P^dagger is w^(-1/2) W(1, 1) at odd q and Y at q = 2.
        "P": ("Y0" if q == 2 else phased((q - 1) // 2, "Y0"), "Z0"),
        "P_INV": ("-Y0" if q == 2 else phased((q + 1) // 2, f"X0*{power('Z', 0, -1)}"), "Z0"),
    }
    if name in one:
        x, z = one[name]
        return (x,), (z,)
    two = {
        "CNOT": (("X0*X1", "X1"), ("Z0", f"{power('Z', 0, -1)}*Z1")),
        "CNOT_INV": ((f"X0*{power('X', 1, -1)}", "X1"), ("Z0", "Z0*Z1")),
        "CZ": (("X0*Z1", "Z0*X1"), ("Z0", "Z1")),
        "CZ_INV": ((f"X0*{power('Z', 1, -1)}", f"{power('Z', 0, -1)}*X1"), ("Z0", "Z1")),
        "SWAP": (("X1", "X0"), ("Z1", "Z0")),
    }
    return two.get(name)


def gate_facts(name: str, dimension: int = 2) -> GateFacts:
    """
    The facts of one gate at qudit dimension q.

    Args:
        name (str): A gate name or alias of `Circuit.add_gate`, in any case.
        dimension (int): The prime q.

    Raises:
        ValueError: If q is not prime or sdim has no such gate.
    """
    q = int(dimension)
    if not _is_prime_dimension(q):
        raise ValueError(f"the qudit dimension must be prime, not {dimension!r}")
    table = GateData(q)
    gate_id = table.get_gate_id(name.upper())
    if gate_id is None:
        raise ValueError(f"sdim has no gate named {name!r}")
    name = table.get_gate_name(gate_id)
    arg_count = table.gateMap[name].arg_count
    images = _images(name, q)
    order = {"I": 1, "H": 2 if q == 2 else 4, "H_INV": 2 if q == 2 else 4, "P": 4 if q == 2 else q,
             "P_INV": 4 if q == 2 else q, "SWAP": 2}.get(name)
    if order is None and name in ("X", "X_INV", "Z", "Z_INV", "CNOT", "CNOT_INV", "CZ", "CZ_INV", "CCZ"):
        order = q
    if name in ("T", "T_INV"):
        order = 8 if q == 2 else 9 if q == 3 else q  # at q = 3 the phases are ninth roots of unity
    inverse = _INVERSES.get(name)
    if name == "MUL" or (name in ("CCZ", "CH") and q == 2):
        inverse = name
    symmetric = None
    if arg_count == 2 and name != "N2":
        symmetric = name in ("CZ", "CZ_INV", "SWAP") or (q == 2 and name in ("CS", "CS_INV"))
    if name == "CCZ":
        symmetric = True
    return GateFacts(
        name=name,
        aliases=tuple(alias for alias, main in table.aliasMap.items() if main == name),
        num_qudits=arg_count if arg_count else 3 if name == "CCZ" else None,
        is_unitary=name in _UNITARY,
        produces_measurements=name in _RECORDS,
        is_reset=name == "RESET",
        is_noisy=name in _NOISE,
        is_symmetric=symmetric,
        order=order,
        inverse=inverse,
        hadamard_conjugated=_HADAMARD.get(name),
        x_images=None if images is None else images[0],
        z_images=None if images is None else images[1],
    )


def num_measurements(instruction) -> int:
    """
    The records one `CircuitInstruction` adds, as `rec[...]` counts them.

    RESET adds none, although `sample_measurements` gives it a column.
    """
    return 1 if instruction.name in _RECORDS else 0


def reference_values(circuit) -> tuple[tuple, tuple]:
    """
    (detector values, observable values) of one shot without noise, each mod q, in circuit order.

    Stim's `Circuit.reference_detector_and_observable_signs` for qudits.  `sample_detectors` gives
    shifts from these values.  A detector that is not fixed without noise gets the value of this
    one shot.  Observables with an index come first, each at its number.

    Raises:
        ValueError: For an expression that is not linear in its records, an observable that reads a
            Pauli product, and a SWEEP.
    """
    circuit = one_added_up(circuit)
    q = circuit.dimension
    if has_parts(circuit, (SWEEP_ID,)):
        raise _non_clifford_gate_error(SWEEP, "reference_values")
    if has_parts(circuit):
        if any(op.gate_id == OBSERVABLE_PART_ID and "pauli" in op.params for op in circuit.operations):
            raise _non_clifford_gate_error(OBSERVABLE_PART, "reference_values")
        circuit = lowered(circuit).circuit
    clean = circuit.copy()
    clean.operations = [op for op in circuit.operations if op.name not in _NOISE]
    records: list = []
    columns = [op.name for op in clean.operations if op.name in _COLUMNS]
    if any(name in _RECORDS for name in columns):
        row = Program(clean).sample_measurements(1)[0]
        records = [int(v) for v, name in zip(row, columns, strict=True) if name in _RECORDS]
    seen = 0
    detectors: list = []
    observables: list = []
    for op in clean.operations:
        if op.name in _RECORDS:
            seen += 1
            continue
        if op.name not in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            continue
        source = (op.params or {}).get("expr", "0")
        # rec[-k] counts from the last record so far, rec[k] from the first.
        absolute = _RELATIVE.sub(lambda m: f"rec[{seen - int(m[1])}]", source)
        form = _linear_form(absolute, q)
        if form is None or any(not 0 <= j < seen for j in form[1]):
            raise ValueError(f"{op.name} expression {source!r} is not a linear expression of the records before it")
        value = (form[0] + sum(c * records[j] for j, c in form[1].items())) % q
        (detectors if op.name == "DETECTOR" else observables).append(value)
    return tuple(detectors), tuple(observables)
