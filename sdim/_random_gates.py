"""
Random Clifford gates that are made while they are used, so that a circuit of any length takes no memory.

Gate number i of a stream depends on the seed, on i and on the arguments only.  The gates are made in blocks of
BLOCK_GATES, and a block can be made on its own, which also gives U^dagger P U: the blocks in reverse order.
"""

from __future__ import annotations

import numpy as np

from ._pauli_run import PauliRun
from ._pauli_string import PauliString, check_dimension
from .circuit import Circuit

BLOCK_GATES = 1 << 16
# By gate id (see sdim.gatedata): the names that have no parameter.
_NAMES = (None, "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")
_DEFAULT = ("H", "P", "CNOT", "X", "Z", "H_INV", "P_INV", "CNOT_INV", "X_INV", "Z_INV", "CZ", "CZ_INV")


class RandomGates:
    """
    num_gates gates, each a name drawn uniformly from gate_set on uniform qudits, two different ones for CNOT, CZ
    and SWAP.  On one qudit only the one-qudit gates of the set are drawn.

    Attributes:
        num_qudits, num_gates, dimension, seed (int): seed is the one given, or a drawn one.
    """

    def __init__(self, num_qudits: int, num_gates: int, dimension: int = 2, *, seed=None, gate_set=None):
        """
        Args:
            seed (int): Not negative.  Equal seeds give equal gates on every platform.
            gate_set (sequence of str): Names among H, P, X, Z, CNOT, CZ, SWAP and the _INV forms, by default all
                but SWAP, the gates of sdim.random_circuit.
        """
        q = check_dimension(dimension)
        n, count = int(num_qudits), int(num_gates)
        if n < 1 or count < 0:
            raise ValueError("there must be a qudit, and the number of gates cannot be negative.")
        names = _DEFAULT if gate_set is None else tuple(gate_set)
        unknown = [name for name in names if name not in _NAMES[1:]]
        if unknown:
            raise ValueError(f"{unknown[0]!r} is not one of {', '.join(_NAMES[1:])}.")
        ids = np.array([_NAMES.index(name) for name in names], dtype=np.int64)
        if n == 1:
            ids = ids[ids < 9]
        if not len(ids):
            raise ValueError("there is no gate to draw.")
        self.num_qudits, self.num_gates, self.dimension = n, count, q
        self.seed = int(np.random.SeedSequence().entropy if seed is None else seed)
        self._ids = ids

    def __len__(self) -> int:
        return self.num_gates

    @property
    def num_blocks(self) -> int:
        return (self.num_gates + BLOCK_GATES - 1) // BLOCK_GATES

    def block(self, index: int):
        """(gate ids, qudits, targets) of one block, int64.  The target of a one-qudit gate means nothing."""
        index = range(self.num_blocks)[index]
        n = self.num_qudits
        rng = np.random.default_rng([self.seed, index])
        # The whole block is drawn even when the stream ends inside it, so that a longer stream starts the same.
        ids = self._ids[rng.integers(len(self._ids), size=BLOCK_GATES)]
        qudits = rng.integers(n, size=BLOCK_GATES)
        targets = (qudits + 1 + rng.integers(max(n - 1, 1), size=BLOCK_GATES)) % n
        size = min(BLOCK_GATES, self.num_gates - index * BLOCK_GATES)
        return ids[:size], qudits[:size], targets[:size]

    def __iter__(self):
        """(name, qudit, target) for each gate, with target None for a one-qudit gate."""
        for index in range(self.num_blocks):
            for gate, a, b in zip(*(part.tolist() for part in self.block(index))):
                yield _NAMES[gate], a, b if gate >= 9 else None

    def circuit(self) -> Circuit:
        """The same gates as a Circuit, which holds them all."""
        made = Circuit(self.num_qudits, self.dimension)
        for name, a, b in self:
            made.add_gate(name, a, b)
        return made

    def conjugate(self, strings: PauliString, *, inverse: bool = False) -> PauliString:
        """
        U P U^dagger, or U^dagger P U, for the circuit U of these gates and a string or an array of them, in the
        memory of the strings and one block.
        """
        n, q = self.num_qudits, self.dimension
        strings = strings._now()
        if len(strings) != n or strings.dimension != q:
            raise ValueError(f"the gates act on {n} qudits of dimension {q}, not on strings of {len(strings)} of "
                             f"dimension {strings.dimension}.")
        blocks = range(self.num_blocks)
        for index in reversed(blocks) if inverse else blocks:
            run = PauliRun._of_gates(n, q, *self.block(index))
            strings = strings.before(run) if inverse else strings.after(run)
        return strings
