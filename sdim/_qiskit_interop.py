"""
Conversion from and to Qiskit, which has qubits only, so at q = 2.

The names are not public yet, see docs/proposals/circuit-utilities.md.  Qiskit is not a dependency
of sdim: it is imported when one of these functions is first called.

Order of qubits.  Qudit k of sdim is qubit k of Qiskit, in gates, Pauli strings and tableaus alike.
What differs is how Qiskit writes them: in a Pauli label and in the index of a statevector, qubit 0
is the rightmost letter and the lowest bit.  In str(PauliString) of sdim, qudit 0 is the leftmost
letter.
"""

from __future__ import annotations

import importlib

from .circuit import Circuit
from . import _circuit_utilities as utilities

# Qiskit's gate name -> the sdim gates that do the same, up to a global phase, as (name, qubit
# positions) in circuit order.
_FROM_QISKIT = {
    "id": [("I", 0)],
    "x": [("X", 0)],
    "y": [("Z", 0), ("X", 0)],
    "z": [("Z", 0)],
    "h": [("H", 0)],
    "s": [("P", 0)],
    "sdg": [("P_INV", 0)],
    "sx": [("H", 0), ("P", 0), ("H", 0)],
    "sxdg": [("H", 0), ("P_INV", 0), ("H", 0)],
    "cx": [("CNOT", 0, 1)],
    "cy": [("P_INV", 1), ("CNOT", 0, 1), ("P", 1)],
    "cz": [("CZ", 0, 1)],
    "swap": [("SWAP", 0, 1)],
    "iswap": [("P", 0), ("P", 1), ("H", 0), ("CNOT", 0, 1), ("CNOT", 1, 0), ("H", 1)],
    "dcx": [("CNOT", 0, 1), ("CNOT", 1, 0)],
    "ecr": [("P", 0), ("H", 1), ("P", 1), ("H", 1), ("CNOT", 0, 1), ("X", 0)],
    "measure": [("M", 0)],
    "reset": [("RESET", 0)],
}
# sdim's gate name -> the Qiskit methods of QuantumCircuit that do the same.
_TO_QISKIT = {
    "I": ("id",), "X": ("x",), "X_INV": ("x",), "Z": ("z",), "Z_INV": ("z",),
    "H": ("h",), "H_INV": ("h",), "P": ("s",), "P_INV": ("sdg",),
    "CNOT": ("cx",), "CNOT_INV": ("cx",), "CZ": ("cz",), "CZ_INV": ("cz",), "SWAP": ("swap",),
    "MUL": ("id",), "RESET": ("reset",),
}
# The sign of a Pauli label by the power of i in front of its letters.
_SIGNS = ("", "i", "-", "-i")


def _qiskit(module: str = "qiskit"):
    """A module of Qiskit.  Not an import statement, since Qiskit is no dependency of sdim."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError("Converting from or to Qiskit needs Qiskit: pip install qiskit") from error


def _qubits_only(dimension: int) -> None:
    if dimension != 2:
        raise ValueError(f"Qiskit has qubits only, so only q = 2 converts to it, not q = {dimension}.")


def to_qiskit_label(string) -> str:
    """
    A single PauliString at q = 2 as a Qiskit label, such as "-iIZX".  Needs no Qiskit.

    Qudit 0 is the rightmost letter.

    Args:
        string (PauliString): One string.

    Returns:
        str: The sign and then the letters of qudits n - 1 to 0.
    """
    _qubits_only(string.dimension)
    string._single("to_qiskit_label")
    letters = "".join("IXZY"[x + 2 * z] for x, z in zip(string.x.tolist(), string.z.tolist()))
    return _SIGNS[int(string.weyl_phase)] + letters[::-1]


def to_qiskit(value):
    """
    A Circuit, PauliString or CliffordTableau at q = 2 as the Qiskit object of the same meaning.

    A Circuit becomes a QuantumCircuit that does the same up to a global phase.  Its records are the
    bits of a classical register "rec", in order.  H_INV, X_INV, Z_INV, CNOT_INV and CZ_INV are
    Qiskit's h, x, z, cx and cz, M_X is h, measure, h, and RESET is reset.  TICK is a barrier on all
    qubits, also one that came from a barrier on some of them.  SPP and SPP_INV are written out in
    h, s, sdg, x, z and cx.  Noise, T and the other non-Clifford gates, FEEDBACK, SWEEP, DETECTOR
    and the other annotations raise a ValueError.

    A PauliString becomes a Pauli, a list of them in an array of one axis a PauliList, and a
    CliffordTableau a Clifford.  Qubit k is qudit k.  Qiskit writes qubit 0 rightmost in labels and
    lowest in statevector indices.

    Args:
        value (Circuit, PauliString or CliffordTableau): What to convert.

    Returns:
        QuantumCircuit, Pauli, PauliList or Clifford.

    Raises:
        ValueError: For q other than 2, or an operation without a Qiskit counterpart.
        ImportError: If Qiskit is not installed.
    """
    if isinstance(value, Circuit):
        return _circuit_to_qiskit(value)
    from ._clifford_tableau import CliffordTableau
    from ._pauli_string import PauliString
    if isinstance(value, PauliString):
        _qubits_only(value.dimension)
        info = _qiskit("qiskit.quantum_info")
        if not value.shape:
            return info.Pauli(to_qiskit_label(value))
        if len(value.shape) != 1:
            raise ValueError(f"A PauliList has one axis, and these strings have the shape {value.shape}.")
        return info.PauliList([to_qiskit_label(string) for string in value])
    if isinstance(value, CliffordTableau):
        _qubits_only(value.dimension)
        import numpy as np
        clifford = _qiskit("qiskit.quantum_info").Clifford
        blocks = [np.concatenate([images.x, images.z, images.weyl_phase[:, None] // 2], axis=1)
                  for images in (value.xs, value.zs)]
        return clifford(np.concatenate(blocks).astype(bool))
    raise TypeError(f"to_qiskit takes a Circuit, PauliString or CliffordTableau, not {type(value).__name__}.")


def _circuit_to_qiskit(circuit: Circuit):
    _qubits_only(circuit.dimension)
    qiskit = _qiskit()
    arrays = utilities.ops_array(circuit)
    names = {gate: circuit.gate_data.get_gate_name(gate) for gate in set(arrays.gate.tolist())}
    records = sum(1 for gate in arrays.gate.tolist() if names[gate] in ("M", "M_X"))
    made = qiskit.QuantumCircuit(qiskit.QuantumRegister(circuit.num_qudits, "q"),
                                 *([qiskit.ClassicalRegister(records, "rec")] if records else []))
    steps = {utilities._H: "h", utilities._P: "s", utilities._CNOT: "cx", utilities._X: "x",
             utilities._X_INV: "x", utilities._Z: "z", utilities._Z_INV: "z"}
    operations, record = None, 0
    for i, (gate, qudit, target) in enumerate(zip(arrays.gate.tolist(), arrays.qudit.tolist(),
                                                  arrays.target.tolist())):
        name = names[gate]
        if name in _TO_QISKIT:
            qubits = (qudit,) if target < 0 else (qudit, target)
            getattr(made, _TO_QISKIT[name][0])(*qubits)
        elif name in ("M", "M_X"):
            if name == "M_X":
                made.h(qudit)
            made.measure(qudit, record)
            if name == "M_X":
                made.h(qudit)
            record += 1
        elif name == "TICK":
            made.barrier()
        elif name in ("SPP", "SPP_INV"):
            operations = circuit.operations if operations is None else operations
            product = utilities.parse_pauli_product(operations[i].params["pauli"], 2, circuit.num_qudits)
            qubits = [factor[0] for factor in product.factors]
            for step, at, count in utilities._spp_word(gate, product.factors, product.negated, 2):
                # P has order 4 and the other gates order 2.
                for _ in range(count % (4 if step == utilities._P else 2)):
                    getattr(made, steps[step])(*[qubits[k] for k in at])
        else:
            raise ValueError(f"{name} (operation {i}) has no counterpart in a Qiskit circuit.")
    return made


def from_qiskit(value):
    """
    A Qiskit QuantumCircuit, Pauli, PauliList or Clifford as sdim's Circuit, PauliString or
    CliffordTableau at q = 2.

    A circuit keeps Qiskit's qubit numbers as qudit numbers.  It may hold id, x, y, z, h, s, sdg,
    sx, sxdg, cx, cy, cz, swap, iswap, dcx and ecr, measure, reset and barrier.  The unitary part is
    the same up to a global phase.  Each measurement is the next record, whichever classical bit it
    writes.  A barrier on any qubits becomes a TICK, which does not say which it held, so to_qiskit
    writes it back as a barrier on all of them.  A gate with a condition is refused.  Pulse
    calibrations are ignored: they say how a device runs a gate, not what it does.

    Pauli strings and tableaus keep their signs.  Qudit k is qubit k, so the label "XZ" of Qiskit is
    the string with Z on qudit 0 and X on qudit 1.

    Args:
        value: What to convert.

    Returns:
        Circuit, PauliString or CliffordTableau.

    Raises:
        ValueError: For any other instruction, such as a rotation, t, a gate of your own or a
            conditional block, naming it.
        ImportError: If Qiskit is not installed.
    """
    qiskit, info = _qiskit(), _qiskit("qiskit.quantum_info")
    if isinstance(value, qiskit.QuantumCircuit):
        return _circuit_from_qiskit(value)
    from ._pauli_string import PauliString
    if isinstance(value, info.Pauli):
        return _string_from_label(value.to_label())
    if isinstance(value, info.PauliList):
        return PauliString.stack([_string_from_label(label) for label in value.to_labels()], dimension=2,
                                 num_qudits=value.num_qubits)
    if isinstance(value, info.Clifford):
        from ._clifford_tableau import CliffordTableau
        n, table = value.num_qubits, value.tableau.astype("int64")
        xs, zs = (PauliString.weyl(part[:, :n], part[:, n:2 * n], 2, 2 * part[:, 2 * n])
                  for part in (table[:n], table[n:]))
        return CliffordTableau.from_conjugated_generators(xs=xs, zs=zs)
    raise TypeError(f"from_qiskit takes a QuantumCircuit, Pauli, PauliList or Clifford, not {type(value).__name__}.")


def _string_from_label(label: str):
    from ._pauli_string import PauliString
    letters = label.lstrip("-i")
    sign = _SIGNS.index(label[:len(label) - len(letters)])
    letters = letters[::-1]
    return PauliString.weyl([int(c in "XY") for c in letters], [int(c in "ZY") for c in letters], 2, sign)


def _circuit_from_qiskit(source) -> Circuit:
    library = _qiskit("qiskit.circuit.library")
    standard = {name: gate.base_class for name, gate in library.get_standard_gate_name_mapping().items()}
    made = Circuit(source.num_qubits, 2)
    index = {qubit: k for k, qubit in enumerate(source.qubits)}
    for i, instruction in enumerate(source.data):
        operation = instruction.operation
        name = operation.name
        # Qiskit 1.x puts a condition (c_if) on the operation itself.  Its `condition` property warns
        # that it is deprecated, so the attribute behind it is read.
        if getattr(operation, "_condition", None) is not None:
            raise ValueError(f"The Qiskit instruction {name!r} (number {i}) has a condition, which does not "
                             "convert.")
        if name == "barrier":
            made.add_gate("TICK")
            continue
        steps = _FROM_QISKIT.get(name)
        # A gate of the user's own can have the name of a standard one.
        closed = getattr(operation, "ctrl_state", 1) != 1
        if steps is None or closed or operation.base_class is not standard.get(name):
            raise ValueError(f"The Qiskit instruction {name!r} (number {i}) has no counterpart in sdim. "
                             "Clifford gates, measure, reset and barrier convert.")
        qubits = [index[qubit] for qubit in instruction.qubits]
        for step, *at in steps:
            made.add_gate(step, *[qubits[k] for k in at])
    return made
