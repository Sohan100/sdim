"""The reference shot of a call that ran on the object of a circuit."""
from __future__ import annotations

from ._frame_forward import _NAMES, PendingFrame
from .circuit import Circuit

MEASURE_RESET = 1000        # the row of MR in circuit_core.hpp, an M and a RESET for each qudit in turn

class PendingShot(PendingFrame):
    """The reference shot of a call on an object, which later changes of the circuit don't reach."""

    def __init__(self, core, seed: int):
        self.core, self.seed, self.initial = core, seed, None
        # Both dispatch and the call under the lock ask for the dimensions.
        # A native circuit object's dimensions are fixed when it is made.
        self._size = core.num_qudits, core.dimension

    plan = property(lambda self: self)

    n = property(lambda self: self.core.num_qudits)
    q = property(lambda self: self.core.dimension)

    @property
    def size(self):
        return self._size

    def circuit(self):
        """The circuit without its noise and its detectors."""
        core = self.core

        def add(to, first, end):
            while first < end:
                gate, *rest = core.row(first)
                first += 1
                if gate == -1:
                    rounds, body, _ = rest
                    one = Circuit(core.num_qudits, core.dimension)
                    add(one, first, first + body)
                    for _ in range(rounds):
                        to += one
                    first += body
                elif gate == MEASURE_RESET:
                    for qudit in rest[1]:
                        to.add_gate("M", qudit)
                        to.add_gate("RESET", qudit)
                elif 1 <= gate <= 16:
                    words = rest[1]
                    to.add_gates(_NAMES[gate], *((words[::2], words[1::2]) if 9 <= gate <= 13 else (words,)))
                elif gate == 22:
                    to.add_gates("MUL", rest[1], a=rest[4])

        out = Circuit(core.num_qudits, core.dimension)
        add(out, 0, core.rows())
        return out
