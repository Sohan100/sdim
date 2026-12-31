"""
NumPy's legacy integer draws, with the same bytes on every platform.

`np.random.randint` without a dtype draws NumPy's default integer type, a C long: 64 bits on
Linux and macOS, 32 bits on Windows. The draws then differ between platforms, and on Windows an
upper bound above 2**31 raises "high is out of bounds for int32" (q**2 for the qudit dimension q
passes 2**31 from q = 46341 on). sdim draws its random Pauli exponents through `randint` below,
which always asks for int64.
"""

import os as _os
import sys as _sys

import numpy as np

from . import _extension

_unread = None


def unread_draws():
    """
    A np.random.RandomState for draws that nobody reads, such as the noise shot of a build that needs the
    circuit's operations only. NumPy's global generator is left alone. Saving its state and putting
    it back after the draws would make a thread that drew in between draw the same numbers again.
    """
    global _unread
    generator = _unread
    if generator is None:
        generator = _unread = np.random.RandomState(0)
    return generator


def _after_fork_in_child():
    """Another thread may have held the generator's lock when the process forked."""
    global _unread
    _unread = None


# Without the extension every sampler draws with NumPy's generator, and numba asks for it too, so numpy.random is
# loaded now. A first load at a first shot could be asked for again by a signal handler while it runs, which
# NumPy answers with a RecursionError.
if _extension.absent():
    import numpy.random  # noqa: F401


if hasattr(_os, "register_at_fork"):
    _os.register_at_fork(after_in_child=_after_fork_in_child)


def draw_seed() -> int:
    """
    64 bits that seed a sampler: int(np.random.randint(0, 2 ** 64, dtype=np.uint64)), one draw of NumPy's
    global generator.

    While `numpy.random` is not loaded, nobody can have seeded that generator or drawn from it, and its
    state would come from the system when it loads. The bits then come from the system directly, with the
    same law, and a new process does not pay for the import. NumPy releases that load `numpy.random` with
    `import numpy` always take the draw.
    """
    if "random" not in vars(np):
        return int.from_bytes(_os.urandom(8), "little")
    return int(np.random.randint(0, 2 ** 64, dtype=np.uint64))


def randint(low, high, size=None, rng=None):
    """
    `np.random.randint(low, high, size, dtype=np.int64)` from NumPy's global generator.

    int64 is the default on Linux and macOS, so the draws there are the ones sdim always made.
    On Windows they are now the same as on Linux and macOS (before, they were 32-bit draws, a
    different stream, which raised for bounds above 2**31).

    Args:
        low (int): The smallest value.
        high (int): One more than the largest value, at most 2**63 - 1.
        size (int or tuple, optional): The output shape, None for one value.
        rng (optional): A np.random.RandomState to draw from instead of the global generator.

    Returns:
        numpy.ndarray or numpy.int64: The draws.
    """
    return (np.random if rng is None else rng).randint(low, high, size=size, dtype=np.int64)
