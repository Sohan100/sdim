"""
The tableau of a Clifford unitary, and the unitary of a tableau, for a few qudits.

A unitary acts on q^n amplitudes, the digit of qudit 0 being the most significant ("big" endian,
as in `sdim.unitary`).  The tableau holds U X_k U^dag and U Z_k U^dag as `Pauli`s.
"""

from __future__ import annotations

import cmath
import functools
import math

import numpy as np

from ._pauli import Pauli
from ._primes import isprime
from ._arrays import same_array

__all__ = ["CliffordTableau", "tableau_from_unitary", "unitary_from_tableau"]

# Larger matrices do not fit in memory.
_MAX_DIMENSION = 1 << 14


class CliffordTableau:
    """
    The action of a Clifford unitary on the Paulis.

    Attributes:
        dimension (int): The prime q.
        x_images (list[Pauli]): U X_k U^dag for each qudit k.
        z_images (list[Pauli]): U Z_k U^dag for each qudit k.
    """

    def __init__(self, x_images: list, z_images: list):
        if len(x_images) != len(z_images) or not x_images:
            raise ValueError("a tableau needs one X image and one Z image for each qudit")
        q = x_images[0].dimension
        n = len(x_images)
        if not isprime(q):
            raise ValueError(f"the dimension must be prime, not {q}")
        for pauli in [*x_images, *z_images]:
            if pauli.dimension != q or any(not 0 <= k < n for k in pauli.factors):
                raise ValueError(f"the images of a tableau on {n} qudits of dimension {q} must act on those")
        self.dimension, self.x_images, self.z_images = q, list(x_images), list(z_images)

    @property
    def num_qudits(self) -> int:
        return len(self.x_images)

    def __eq__(self, other):
        if not isinstance(other, CliffordTableau):
            return NotImplemented
        return (self.x_images, self.z_images) == (other.x_images, other.z_images)

    def __str__(self) -> str:
        lines = [f"X{k} -> {pauli}" for k, pauli in enumerate(self.x_images)]
        lines += [f"Z{k} -> {pauli}" for k, pauli in enumerate(self.z_images)]
        return "\n".join(lines)


def _close(a, b, atol: float) -> bool:
    return np.abs(a - b).max() <= atol


@functools.lru_cache(maxsize=8)
def _space(q: int, n: int):
    """The `_Space` of n qudits, shared and not to be changed."""
    return _Space(q, n)


class _Space:
    """The basis states of n qudits, and Weyl operators as permutations with phases."""

    def __init__(self, q: int, n: int):
        self.q, self.n, self.size = q, n, q ** n
        self.weight = q ** np.arange(n - 1, -1, -1, dtype=np.int64)
        self.digits = (np.arange(self.size, dtype=np.int64)[:, None] // self.weight) % q      # (size, n)
        # Roots of unity: powers of w at odd q, of i at q = 2 where W(1, 1) = i X Z.
        self.order = 4 if q == 2 else q
        self.roots = np.exp(2j * np.pi * np.arange(self.order, dtype=np.int64) / self.order)
        if q == 2:
            self.roots = np.array([1, 1j, -1, -1j])

    def weyl(self, pauli: Pauli) -> tuple:
        """(target, factor) with w^phase W(u) |s> = factor[s] |target[s]>."""
        q = self.q
        x, z = np.zeros(self.n, np.int64), np.zeros(self.n, np.int64)
        for k, (a, b) in pauli.factors.items():
            x[k], z[k] = a, b
        target = ((self.digits + x) % q) @ self.weight
        along = self.digits @ z
        if q == 2:
            power = (2 * along + int(x @ z) + 2 * pauli.phase) % 4
        else:
            power = (along + (int(x @ z) % q) * ((q + 1) // 2) + pauli.phase) % q
        return target, self.roots[power]


def tableau_from_unitary(matrix, dimension: int = 2, *, atol: float = 1e-6) -> CliffordTableau:
    """
    The tableau of a Clifford unitary.

    Args:
        matrix (array): A q^n x q^n unitary, qudit 0 the most significant digit.
        dimension (int): The prime q.
        atol (float): Largest error allowed in an entry.

    Returns:
        CliffordTableau: The images of X and Z.  The global phase of the matrix is lost.

    Raises:
        ValueError: If the matrix is not a unitary of q^n rows, or not a Clifford operation.
    """
    q = int(dimension)
    if not isprime(q):
        raise ValueError(f"the dimension must be prime, not {q}")
    u = np.asarray(matrix, dtype=np.complex128)
    size = u.shape[0] if u.ndim == 2 else 0
    n = 0
    while q ** (n + 1) <= size:
        n += 1
    if u.ndim != 2 or u.shape[1] != size or n == 0 or q ** n != size:
        raise ValueError(f"expected a square matrix of q^n rows with q = {q}, got shape {u.shape}")
    if size > _MAX_DIMENSION:
        raise ValueError(f"a matrix of {size} rows is above the limit of {_MAX_DIMENSION}")
    if not _close(u @ u.conj().T, np.eye(size), atol):
        raise ValueError("the matrix is not unitary")
    space = _space(q, n)
    refused = ValueError("the unitary is not a Clifford operation")
    # The columns 0 and e_k of U^dag, which give the columns of an image M = U P U^dag.
    probes = u.conj().T[:, np.concatenate([[0], space.weight])]

    def image(generator: Pauli) -> Pauli:
        target, factor = space.weyl(generator)
        moved = np.empty_like(probes)
        moved[target] = factor[:, None] * probes
        columns = u @ moved
        # M = c W(x, z) sends |0> to |x>, and |e_k> to |x + e_k> with a further factor w^(z_k).
        top = int(np.argmax(np.abs(columns[:, 0])))
        x = space.digits[top]
        z = np.zeros(n, np.int64)
        for k in range(n):
            digits = x.copy()
            digits[k] = (digits[k] + 1) % q
            ratio = columns[digits @ space.weight, k + 1] / columns[top, 0]
            if not abs(abs(ratio) - 1) < 1e-3:
                raise refused
            z[k] = int(round(cmath.phase(ratio) * q / (2 * np.pi))) % q
        factors = {k: (int(x[k]), int(z[k])) for k in range(n)}
        bare = Pauli(factors, q)
        _, plain = space.weyl(bare)
        ratio = columns[top, 0] / plain[0]
        steps = 2 if q == 2 else q
        found = Pauli(factors, q, int(round(cmath.phase(ratio) * steps / (2 * np.pi))) % steps)
        # U P = M U over the whole matrix.
        p_target, p_factor = target, factor
        m_target, m_factor = space.weyl(found)
        left = u[:, p_target] * p_factor
        right = np.empty_like(u)
        right[m_target] = m_factor[:, None] * u
        if not _close(left, right, atol):
            raise refused
        return found

    return CliffordTableau([image(Pauli({k: (1, 0)}, q)) for k in range(n)],
                           [image(Pauli({k: (0, 1)}, q)) for k in range(n)])


def _check_commutators(tableau: CliffordTableau) -> None:
    """The images must commute and fail to commute as X and Z do."""
    q, n = tableau.dimension, tableau.num_qudits
    x = np.zeros((2 * n, n), np.int64)
    z = np.zeros((2 * n, n), np.int64)
    for row, pauli in enumerate([*tableau.x_images, *tableau.z_images]):
        for k, (a, b) in pauli.factors.items():
            x[row, k], z[row, k] = a, b
    products = (x @ z.T - z @ x.T) % q
    want = np.zeros((2 * n, 2 * n), np.int64)
    want[:n, n:] = np.eye(n)
    want[n:, :n] = (q - 1) * np.eye(n)
    if not same_array(products, want % q):
        raise ValueError("not the tableau of a unitary: its images do not commute as X and Z do")


def unitary_from_tableau(tableau: CliffordTableau) -> np.ndarray:
    """
    The unitary of a tableau.

    Args:
        tableau (CliffordTableau): Images of X and Z.

    Returns:
        numpy.ndarray: The q^n x q^n matrix, qudit 0 the most significant digit.  Its global phase
            makes the first nonzero entry of the first column real and positive.

    Raises:
        ValueError: If the images do not commute as X and Z do, or the matrix is too large.
    """
    q, n = tableau.dimension, tableau.num_qudits
    if q ** n > _MAX_DIMENSION:
        raise ValueError(f"a matrix of {q ** n} rows is above the limit of {_MAX_DIMENSION}")
    _check_commutators(tableau)
    space = _space(q, n)

    def apply(action, vectors):
        target, factor = action
        out = np.empty_like(vectors)
        out[target] = factor.reshape((-1,) + (1,) * (vectors.ndim - 1)) * vectors
        return out

    z_actions = [space.weyl(p) for p in tableau.z_images]
    # U|0> is the state that every image of Z leaves alone: project basis states until one stays.
    for start in range(space.size):
        state = np.zeros(space.size, complex)
        state[start] = 1
        for action in z_actions:
            term = state
            for _ in range(q - 1):
                term = apply(action, term)
                state = state + term
            state = state / q
        norm = math.sqrt(np.vdot(state, state).real)
        if norm > 0.5 / np.sqrt(space.size):
            break
    state = state / norm
    first = state[np.flatnonzero(np.abs(state) > 0.5 / np.sqrt(space.size))[0]]
    state = state * (abs(first) / first)
    # U|s> = prod_k (image of X_k)^(s_k) U|0>, built one qudit at a time.
    columns = state[:, None]
    for k in range(n - 1, -1, -1):
        action = space.weyl(tableau.x_images[k])
        blocks = [columns]
        for _ in range(q - 1):
            blocks.append(apply(action, blocks[-1]))
        columns = np.concatenate(blocks, axis=1)
    return columns
