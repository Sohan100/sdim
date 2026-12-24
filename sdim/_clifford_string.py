"""
One Clifford operation for each of n qudits, at every prime q.

Names that Stim's CliffordString has mean the same here.  The operation on a qudit is held as the images of X and Z,
which are strings on one qudit, so all of the algebra is that of sdim._pauli_string on arrays.
"""

from __future__ import annotations

import operator

import numpy as np

from ._clifford_tableau import CliffordTableau
from ._pauli_string import PauliString, check_dimension
from .circuit import Circuit

# Stim's names of the operations on a qubit, in its order, with the images of X and Z.
_NAMES = {name: (x, z) for name, x, z in (entry.split() for entry in (
    "I +X +Z", "X +X -Z", "Y -X -Z", "Z -X +Z", "H_XY +Y -Z", "S +Y +Z", "S_DAG -Y +Z", "H_NXY -Y -Z", "H +Z +X",
    "SQRT_Y_DAG +Z -X", "H_NXZ -Z -X", "SQRT_Y -Z +X", "H_YZ -X +Y", "H_NYZ -X -Y", "SQRT_X +X -Y", "SQRT_X_DAG +X +Y",
    "C_XYZ +Y +X", "C_XYNZ +Y -X", "C_NXYZ -Y -X", "C_XNYZ -Y +X", "C_ZYX +Z +Y", "C_ZNYX +Z -Y", "C_NZYX -Z -Y",
    "C_ZYNX -Z +Y"))}
_LETTERS = {"X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
_OTHER_NAMES = {"H_XZ": "H", "SQRT_Z": "S", "SQRT_Z_DAG": "S_DAG", "P": "S", "P_INV": "S_DAG", "H_INV": "H",
                "X_INV": "X", "Z_INV": "Z"}
_GATES = ("X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV")
_SKIPPED = ("TICK", "DETECTOR", "LOGICAL_OBSERVABLE")


def _named(q: int) -> dict:
    """The operations with a name as {name: (label and phase of the image of X, of Z)}, from W(x, z) and w^phase."""
    if q == 2:
        return {name: tuple((*_LETTERS[image[1]], 2 * (image[0] == "-")) for image in images)
                for name, images in _NAMES.items()}
    made = {"I": ((1, 0, 0), (0, 1, 0))}
    for name in _GATES:
        circuit = Circuit(1, q)
        circuit.add_gate(name, 0)
        tableau = CliffordTableau.from_circuit(circuit)
        made[name] = tuple((int(p.x[0, 0]), int(p.z[0, 0]), int(p.weyl_phase[0])) for p in (tableau.xs, tableau.zs))
    return made


class CliffordString:
    """
    n Clifford operations, one for each qudit, each up to its global phase.

    Attributes:
        dimension (int): q.
        xs, zs (PauliString): Arrays of n strings on one qudit, the images of X and of Z under each operation.
    """

    def __init__(self, operations, dimension: int = 2):
        """
        Args:
            operations: An int for that many identities, a text of names with commas between them, a CliffordString, a
                PauliString, a Circuit of gates on one qudit each, or a sequence of names and of CliffordTableaus on
                one qudit.  Names are I and those of sdim's gates, and at q = 2 also those of Stim.
            dimension (int): q.  A string, a circuit and a tableau have their own.
        """
        if isinstance(operations, CliffordString):
            self._set(operations.xs, operations.zs)
        elif isinstance(operations, PauliString):
            operations._single("CliffordString")
            # One string, so the images of X_k and Z_k differ from them by a phase only.
            made = CliffordTableau.from_pauli_string(operations)
            self._set(*_diagonal(made))
        elif isinstance(operations, Circuit):
            self._set(*_of_circuit(operations))
        elif isinstance(operations, (int, np.integer)):
            one = np.ones((operations, 1), dtype=np.int64)
            self._set(PauliString(one, 0 * one, dimension), PauliString(0 * one, one, dimension))
        else:
            if isinstance(operations, str):
                operations = operations.split(",") if operations.strip() else []
            operations = list(operations)
            if operations and isinstance(operations[0], CliffordTableau):
                dimension = operations[0].dimension
            named = _named(check_dimension(dimension))
            pairs = [_one(item, dimension, named) for item in operations]
            labels = np.array(pairs, dtype=np.int64).reshape(len(pairs), 2, 3)
            self._set(*(PauliString.weyl(labels[:, k, :1], labels[:, k, 1:2], dimension, labels[:, k, 2])
                        for k in (0, 1)))

    def _set(self, xs, zs):
        self.dimension, self.xs, self.zs = xs.dimension, xs, zs

    @classmethod
    def _of(cls, xs, zs):
        made = object.__new__(cls)
        made._set(xs, zs)
        return made

    @classmethod
    def random(cls, num_qudits: int, dimension: int = 2, *, rng=None) -> CliffordString:
        """Uniform operations, independent of each other."""
        rng, q, n = np.random.default_rng(rng), check_dimension(dimension), num_qudits
        x, z = np.zeros((2, n), dtype=np.int64)
        left = np.ones(n, dtype=bool)
        while left.any():
            x[left], z[left] = rng.integers(q, size=(2, int(left.sum())))
            left = (x == 0) & (z == 0)
        # The image (c, d) of Z needs x d - z c = 1.  One such pair, and then any multiple of (x, z) more.
        inverse = np.array([pow(v, -1, q) for v in np.where(x != 0, x, z).tolist()], dtype=np.int64)
        by = rng.integers(q, size=n)
        c = (np.where(x != 0, 0, -inverse) + by * x) % q
        d = (np.where(x != 0, inverse, 0) + by * z) % q
        phases = rng.integers(q, size=(2, n)) * (2 if q == 2 else 1)
        return cls._of(PauliString.weyl(x[:, None], z[:, None], q, phases[0]),
                       PauliString.weyl(c[:, None], d[:, None], q, phases[1]))

    @classmethod
    def all_cliffords_string(cls, dimension: int = 2) -> CliffordString:
        """Every operation on one qudit once, q^3 (q^2 - 1) of them, at q = 2 in the order of Stim."""
        if dimension == 2:
            return cls(_NAMES)
        parts = list(CliffordTableau.iter_all(1, dimension))
        return cls._of(*(PauliString.stack([getattr(part, name).row(0) for part in parts]) for name in ("xs", "zs")))

    # ----------------------------------------------------------------------------------------
    # As a sequence

    def __len__(self) -> int:
        return self.xs.shape[0]

    def __eq__(self, other):
        if not isinstance(other, CliffordString):
            return NotImplemented
        return self.xs == other.xs and self.zs == other.zs

    __hash__ = None

    def copy(self) -> CliffordString:
        return self._of(self.xs, self.zs)

    def __getitem__(self, index):
        """A CliffordTableau on one qudit for an int, and a CliffordString for a slice."""
        if isinstance(index, slice):
            return self._of(self.xs.row(index), self.zs.row(index))
        k = self._index(index)
        part = slice(k, k + 1)
        return CliffordTableau._of(self.xs.row(part), self.zs.row(part))

    def _index(self, index) -> int:
        index = operator.index(index)
        if not -len(self) <= index < len(self):
            raise IndexError(f"there is no operation {index} among {len(self)}.")
        return index % len(self)

    def __setitem__(self, index, value) -> None:
        """Sets one operation, or those of a slice, to one name or tableau for all or to a string of as many."""
        q = self.dimension
        rows = np.arange(len(self))[index] if isinstance(index, slice) else np.array([self._index(index)])
        if isinstance(value, (str, CliffordTableau)):
            new = CliffordString([value], q)
        elif isinstance(value, (CliffordString, PauliString)):
            new = CliffordString(value)
            if len(new) != len(rows):
                raise ValueError(f"{len(rows)} operations cannot be set to {len(new)}.")
        else:
            raise TypeError(f"an operation is a name, a tableau or a string, not {type(value).__name__}.")
        if new.dimension != q:
            raise ValueError(f"the operations have dimension {q}, not {new.dimension}.")
        made = []
        for old, part in ((self.xs, new.xs), (self.zs, new.zs)):
            arrays = old.x.copy(), old.z.copy(), old.phase.copy()
            for array, source in zip(arrays, (part.x, part.z, part.phase)):
                array[rows] = source
            made.append(PauliString._of(*arrays, q))
        self._set(*made)

    def __add__(self, other) -> CliffordString:
        """The operations of self and then those of other, on the qudits after."""
        if not isinstance(other, CliffordString):
            return NotImplemented
        return self._joined([self, other])

    @classmethod
    def _joined(cls, strings):
        q = strings[0].dimension
        if any(string.dimension != q for string in strings):
            raise ValueError("the strings have different dimensions.")
        return cls._of(*(PauliString._of(*(np.concatenate([getattr(getattr(string, name), part) for string in strings])
                                           for part in ("x", "z", "phase")), q) for name in ("xs", "zs")))

    # ----------------------------------------------------------------------------------------
    # As operations

    def then(self, second: CliffordString) -> CliffordString:
        """On each qudit the operation of self and then the one of second."""
        self._match(second)
        return self._of(*(second._images(part) for part in (self.xs, self.zs)))

    def _match(self, other):
        if self.dimension != other.dimension or len(self) != len(other):
            raise ValueError(f"{len(self)} operations of dimension {self.dimension} and {len(other)} of dimension "
                             f"{other.dimension} do not go together.")

    def _images(self, strings):
        """The images of an array with one string on one qudit for each operation."""
        return (self.xs ** strings.x[:, 0] * self.zs ** strings.z[:, 0]).times_phase(strings.phase)

    def __mul__(self, other) -> CliffordString:
        """With a CliffordString the operator products, self after other, and with an int that many repetitions."""
        if isinstance(other, CliffordString):
            return other.then(self)
        if isinstance(other, (int, np.integer)):
            if other < 0:
                raise ValueError(f"a string cannot be repeated {other} times.")
            return self._joined([self] * other) if other else self[:0]
        return NotImplemented

    def __rmul__(self, times) -> CliffordString:
        return self * times if isinstance(times, (int, np.integer)) else NotImplemented

    def __iadd__(self, other):
        return self._become(self + other) if isinstance(other, CliffordString) else NotImplemented

    def __imul__(self, other):
        made = self.__mul__(other)
        return made if made is NotImplemented else self._become(made)

    def __ipow__(self, exponent):
        return self._become(self ** exponent)

    def _become(self, other):
        self._set(other.xs, other.zs)
        return self

    def inverse(self) -> CliffordString:
        """The inverse of each operation."""
        q = self.dimension
        # As in CliffordTableau.inverse, for n = 1.
        xs, zs = PauliString(self.zs.z, -self.xs.z, q), PauliString(-self.zs.x, self.xs.x, q)
        return self._of(*(part.times_phase(-self._images(part).phase) for part in (xs, zs)))

    def __pow__(self, exponent: int) -> CliffordString:
        """The power of each operation, for negative exponents a power of its inverse."""
        exponent = operator.index(exponent)
        base = self if exponent >= 0 else self.inverse()
        made, exponent = CliffordString(len(self), self.dimension), abs(exponent)
        while exponent:
            if exponent & 1:
                made = made.then(base)
            exponent >>= 1
            if exponent:
                base = base.then(base)
        return made

    def __call__(self, strings: PauliString) -> PauliString:
        """U P U^dagger for a string or an array of them, and U all operations together."""
        if strings.dimension != self.dimension or strings.num_qudits != len(self):
            raise ValueError(f"{len(self)} operations of dimension {self.dimension} do not act on strings of "
                             f"{strings.num_qudits} qudits of dimension {strings.dimension}.")
        n, q = len(self), self.dimension
        x, z = (part.reshape(-1, n, 1) for part in (strings.x, strings.z))
        images = [PauliString._of(np.broadcast_to(part.x, x.shape), np.broadcast_to(part.z, x.shape),
                                  np.broadcast_to(part.phase, x.shape[:-1]), q) for part in (self.xs, self.zs)]
        made = images[0] ** x[..., 0] * images[1] ** z[..., 0]
        phase = made.phase.sum(axis=-1).reshape(strings.shape) + strings.phase
        return PauliString(made.x.reshape(strings.x.shape), made.z.reshape(strings.x.shape), q, phase)

    def _outputs(self, part):
        """The images as one Weyl operator over all qudits, and the power of w (of -1 at q = 2) that each has too."""
        q = self.dimension
        return PauliString.weyl(part.x[:, 0], part.z[:, 0], q), part.weyl_phase // (2 if q == 2 else 1)

    def x_outputs(self) -> tuple:
        """The images of X on every qudit, as a PauliString without a phase and an int64 array of powers of w."""
        return self._outputs(self.xs)

    def y_outputs(self) -> tuple:
        """`x_outputs` for the Weyl operator of X and Z, which is Y at q = 2."""
        one = np.ones((len(self), 1), dtype=np.int64)
        return self._outputs(self._images(PauliString.weyl(one, one, self.dimension)))

    def z_outputs(self) -> tuple:
        """`x_outputs` for Z."""
        return self._outputs(self.zs)

    def to_tableau(self) -> CliffordTableau:
        """All operations as one on n qudits."""
        n, q = len(self), self.dimension
        return CliffordTableau._of(*(PauliString._of(np.diag(part.x[:, 0]), np.diag(part.z[:, 0]), part.phase.copy(), q)
                                     for part in (self.xs, self.zs))) if n else CliffordTableau(0, q)

    def to_circuit(self) -> Circuit:
        """A circuit with these operations."""
        return self.to_tableau().to_circuit()

    # ----------------------------------------------------------------------------------------
    # As text

    def names(self) -> list:
        """The name of each operation, or the images of X and Z for one that has none, which is only so at odd q."""
        names = {images: name for name, images in reversed(_named(self.dimension).items())}
        made = []
        columns = [part.tolist() for rows in (self.xs, self.zs) for part in (rows.x[:, 0], rows.z[:, 0], rows.weyl_phase)]
        for k, row in enumerate(zip(*columns)):
            made.append(names.get((row[:3], row[3:])) or f"(X -> {self.xs.row(k)}; Z -> {self.zs.row(k)})")
        return made

    def __str__(self) -> str:
        return ",".join(self.names())

    def __repr__(self) -> str:
        return f"<CliffordString {self} of dimension {self.dimension}>"


def _diagonal(tableau: CliffordTableau) -> tuple:
    """(xs, zs) of the operations of a tableau that acts on each qudit alone."""
    n, q = len(tableau), tableau.dimension
    made = []
    for rows in (tableau.xs, tableau.zs):
        x, z = np.diagonal(rows.x), np.diagonal(rows.z)
        made.append(PauliString._of(x.reshape(n, 1).copy(), z.reshape(n, 1).copy(), rows.phase.copy(), q))
    return tuple(made)


def _of_circuit(circuit) -> tuple:
    for op in circuit.operations:
        if op.gate_name not in ("I", "MUL", *_GATES, *_SKIPPED):
            raise ValueError(f"{op.gate_name} is not a Clifford gate on one qudit.")
    return _diagonal(CliffordTableau.from_circuit(circuit))


def _one(item, q: int, named: dict) -> tuple:
    if isinstance(item, CliffordTableau):
        if len(item) != 1 or item.dimension != q:
            raise ValueError(f"an operation acts on one qudit of dimension {q}, not on {len(item)} of dimension "
                             f"{item.dimension}.")
        return tuple((int(p.x[0, 0]), int(p.z[0, 0]), int(p.weyl_phase[0])) for p in (item.xs, item.zs))
    if not isinstance(item, str):
        raise TypeError(f"an operation is a name or a tableau, not {type(item).__name__}.")
    name = item.strip().upper()
    if q == 2:
        name = _OTHER_NAMES.get(name, name)
    if name not in named:
        raise ValueError(f"{item.strip()!r} is not the name of a Clifford gate on one qudit of dimension {q}.")
    return named[name]
