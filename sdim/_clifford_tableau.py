"""
Clifford operations as tableaus at every prime q: the images U X_i U^dagger and U Z_i U^dagger of the
generators, with their phases.  They can be composed and inverted, made from a circuit, from images or from a
list of stabilizers, and turned back into a circuit.

Names that Stim's Tableau has mean the same here.  The state functions at the end work on the tableaus of sdim's
simulator (sdim.tableau.tableau_prime.ExtendedTableau).

A circuit comes from an elimination on the labels: gates after U that turn each image into its generator, undone
in the reverse order.  A power P^k or CNOT^k takes at most two of these gates with MUL gates around them, so the
number of gates is O(n^2) at every q.
"""

from __future__ import annotations

import itertools
import math
import operator

import numpy as np

from . import _backend
from ._lazy_jit import thread_count
from ._matmul_mod import matmul
from ._pauli_rows import _pairs, generators
from ._pauli_run import PauliRun
from ._pauli_string import PauliString, check_dimension, dot
from ._tableau_entries import TableauEntries
from .circuit import Circuit
from .tableau.tableau_prime import ExtendedTableau
from ._arrays import same_array

_BACKEND = "auto"       # of the kernels in native/src/tableau_algebra.cpp, without them NumPy gives the same

_SHARED_TIME = 3e6      # from_circuit uses several threads when one would take this many ns

_INVERSE = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT",
            "SWAP": "SWAP", "MUL": "MUL"}


def _square_root(a: int, q: int):
    """A square root of a mod an odd prime q (Tonelli and Shanks), or None."""
    if a == 0:
        return 0
    if pow(a, (q - 1) // 2, q) != 1:
        return None
    odd, twos = q - 1, 0
    while odd % 2 == 0:
        odd, twos = odd // 2, twos + 1
    z = next(z for z in range(2, q) if pow(z, (q - 1) // 2, q) != 1) if twos > 1 else q - 1
    m, c, t, r = twos, pow(z, odd, q), pow(a, odd, q), pow(a, (odd + 1) // 2, q)
    while t != 1:
        i, power = 0, t
        while power != 1:
            power, i = power * power % q, i + 1
        b = pow(c, 1 << (m - i - 1), q)
        m, c, t, r = i, b * b % q, t * b * b % q, r * b % q
    return r


class _Elimination:
    """Rows of labels, and the gates applied to them so far."""

    def __init__(self, x, z, q):
        self.x, self.z, self.q = x.copy(), z.copy(), q
        self.gates = []         # (name, qudit, target or scalar)

    def scale(self, a, c):
        """MUL: x_a c, z_a / c."""
        if c != 1:
            to = pow(c, -1, self.q)
            self.x[:, a] = self.x[:, a] * c % self.q
            self.z[:, a] = self.z[:, a] * to % self.q
            self.gates.append(("MUL", a, c))

    def _scaled(self, a, c, gate):
        """A gate with MUL c in front of it on qudit a and MUL 1 / c behind it."""
        around = [("MUL", a, c)], [("MUL", a, pow(c, -1, self.q))]
        self.gates += [*around[0], gate, *around[1]] if c != 1 else [gate]

    def _shear(self, a, k):
        """The gates for z_a += k x_a, as P^(c^2) is P between two MUL gates."""
        q = self.q
        for sign, name in ((1, "P"), (-1, "P_INV")):
            root = _square_root(sign * k % q, q) if q > 2 else k
            if root:
                self._scaled(a, root, (name, a, None))
                return
        c = next(c for c in range(1, q) if (rest := (k - c * c) % q) and _square_root(rest, q))
        self._scaled(a, c, ("P", a, None))
        self._scaled(a, _square_root(rest, q), ("P", a, None))

    def hadamard(self, a, inverse=False):
        """x, z = -z, x, or z, -x with inverse.  a may be an array of qudits."""
        x, z = self.x[:, a].copy(), self.z[:, a].copy()
        self.x[:, a], self.z[:, a] = (z, -x % self.q) if inverse else (-z % self.q, x)
        self.gates += [("H_INV" if inverse else "H", int(b), None) for b in np.atleast_1d(a)]

    def swap(self, a, b):
        self.x[:, [a, b]], self.z[:, [a, b]] = self.x[:, [b, a]], self.z[:, [b, a]]
        self.gates.append(("SWAP", a, b))

    def to_x(self, row, i):
        """
        Turns the row, on the qudits from i on, into X_i.  If it has an X part on qudit i already, qudit i gets
        no gate but MUL, P and the control of CNOT.  Returns False, and does nothing, if there is nothing on them.
        """
        q, n = self.q, self.x.shape[1]
        x, z = self.x[row], self.z[row]
        only_z = np.flatnonzero((x[i:] == 0) & (z[i:] != 0)) + i
        if len(only_z):
            self.hadamard(only_z)
        used = np.flatnonzero(self.x[row, i:]) + i
        if not len(used):
            return False
        both = used[self.z[row, used] != 0]
        if len(both):
            k = [int(-b * pow(a, -1, q) % q) for a, b in zip(self.x[row, both].tolist(), self.z[row, both].tolist())]
            self.z[:, both] = (self.z[:, both] + self.x[:, both] * np.array(k)) % q
            for a, power in zip(both.tolist(), k):
                self._shear(a, power)
        if used[0] != i:
            self.swap(i, int(used[0]))
        self.scale(i, pow(int(self.x[row, i]), -1, q))
        targets = np.flatnonzero(self.x[row, i + 1:n]) + i + 1
        if len(targets):
            k = -self.x[row, targets] % q
            self.x[:, targets] = (self.x[:, targets] + self.x[:, i:i + 1] * k) % q
            self.z[:, i] = (self.z[:, i] - matmul(self.z[:, targets], k[:, None], q)[:, 0]) % q
            for b, power in zip(targets.tolist(), k.tolist()):
                minus = 2 < q == power + 1
                self._scaled(i, 1 if minus else power, ("CNOT_INV" if minus else "CNOT", i, b))
        return True

    def inverse_circuit(self, n) -> Circuit:
        """The gates undone, the last one first."""
        circuit = Circuit(n, self.q)
        for name, a, b in reversed(self.gates):
            if name == "MUL":
                circuit.add_gate(name, a, a=pow(b, -1, self.q))
            elif b is None:
                circuit.add_gate(_INVERSE[name] if self.q > 2 or name[0] != "H" else "H", a)
            else:
                circuit.add_gate(_INVERSE[name] if self.q > 2 else name, a, b)
        return circuit


class CliffordTableau(TableauEntries):
    """
    A Clifford operation U on n qudits, up to its global phase.

    Attributes:
        dimension, num_qudits (int): q and n.
        xs, zs (PauliString): Arrays of n strings, U X_i U^dagger and U Z_i U^dagger.
    """

    def __init__(self, num_qudits: int, dimension: int = 2):
        """The identity."""
        eye = np.eye(num_qudits, dtype=np.int64)
        self._set(PauliString(eye, 0 * eye, dimension), PauliString(0 * eye, eye, dimension))

    # A tableau is `_images`, the strings xs and zs, or `_block`, their bits and phases at q = 2.  Each is made from the
    # other when it is first read.  The strings know their own letter signs, and nothing else is derived.
    def _set(self, xs, zs):
        self.num_qudits, self.dimension, self._images, self._block = len(xs), xs.dimension, (xs, zs), None

    @classmethod
    def _of(cls, xs, zs):
        made = object.__new__(cls)
        made._set(xs, zs)
        return made

    # At q = 2 the C++ kernels take and give a whole tableau as one block of bits, (2, 2 n, words), x and then z of
    # the images of all X and all Z, and 2 n phases.  The block and the strings are made from each other when needed.
    @classmethod
    def _of_block(cls, bits, phases, n):
        made = object.__new__(cls)
        made.num_qudits, made.dimension, made._images, made._block = n, 2, None, (bits, phases)
        return made

    def _as_block(self):
        if self._block is None:
            xs, zs = self._images
            bits = np.stack([np.concatenate(parts) for parts in zip(xs._as_words(), zs._as_words())])
            self._block = bits, np.concatenate([xs.phase, zs.phase]).astype(np.uint8)
        return self._block

    def _strings(self):
        if self._images is None:
            (bits, phases), n = self._block, self.num_qudits
            self._images = tuple(PauliString._of_words(bits[0, part], bits[1, part], phases[part], n)
                                 for part in (slice(0, n), slice(n, 2 * n)))
        return self._images

    @property
    def xs(self) -> PauliString:
        return self._strings()[0]

    @property
    def zs(self) -> PauliString:
        return self._strings()[1]

    @staticmethod
    def _new_block(n):
        return np.empty((2, 2 * n, (n + 63) // 64), dtype=np.uint64), np.empty(2 * n, dtype=np.uint8)

    def __len__(self) -> int:
        return self.num_qudits

    def __repr__(self) -> str:
        return f"<CliffordTableau of {len(self)} qudits of dimension {self.dimension}>"

    def __eq__(self, other):
        """Whether both are the same operation, up to a global phase."""
        if not isinstance(other, CliffordTableau):
            return NotImplemented
        if self._block is not None and other._block is not None:
            return self.num_qudits == other.num_qudits and all(map(same_array, self._block, other._block))
        return self.xs == other.xs and self.zs == other.zs

    __hash__ = None

    # ----------------------------------------------------------------------------------------
    # Making tableaus

    @classmethod
    def from_circuit(cls, circuit) -> CliffordTableau:
        """The operation of a circuit of Clifford gates (or of its PauliRun)."""
        run = circuit if isinstance(circuit, PauliRun) else PauliRun(circuit)
        n, q = run.num_qudits, run.dimension
        # A gate on one of the 2 n strings takes about this many ns.
        time = 2 * n * run.count * (0.02 if q == 2 else 0.05)
        threads = thread_count() if time > _SHARED_TIME else 1
        native, parts = _backend._choose(run._backend) is not None, []
        for kind, into in zip("XZ", _pairs(run, 2) if native else (None, None)):
            letters = np.empty(n, dtype=np.int64) if native else None
            parts.append(PauliString._of_words(*generators(run, kind, threads=threads, letters=letters, into=into), n, q, letters))
        return cls._of(*parts)

    @classmethod
    def from_conjugated_generators(cls, *, xs, zs) -> CliffordTableau:
        """
        From the images of X_0, X_1, ... and of Z_0, Z_1, ...

        Args:
            xs, zs (PauliString or sequence of PauliString): n strings on n qudits each.

        Raises:
            ValueError: If their numbers or lengths are wrong, an image does not have the order q, or two of
                them do not commute as the generators do.  The message names them.
        """
        xs, zs = _as_array(xs), _as_array(zs)
        n, q = len(xs), xs.dimension
        xs._match(zs)
        if xs.shape != (n,) or zs.shape != (n,):
            raise ValueError(f"{n} qudits need {n} images of X and of Z, not {xs.shape[0]} and {zs.shape[0]}.")
        for name, images in (("X", xs), ("Z", zs)):
            _check_order(images, lambda k, name=name: f"the image of {name}_{k}")
        eye = np.eye(n, dtype=np.int64)
        for a, b, expected in (("X", "X", 0 * eye), ("Z", "Z", 0 * eye), ("Z", "X", eye)):
            left, right = xs if a == "X" else zs, xs if b == "X" else zs
            wrong = np.argwhere(left.commutators(right) != expected)
            if len(wrong):
                i, j = wrong[0]
                raise ValueError(f"the images of {a}_{i} and {b}_{j}, {left.row(i)} and {right.row(j)}, do not commute "
                                 f"as {a}_{i} and {b}_{j} do.")
        return cls._of(xs, zs)

    @classmethod
    def from_stabilizers(cls, stabilizers, *, allow_redundant: bool = False, allow_underconstrained: bool = False,
                         num_qudits: int | None = None, dimension: int | None = None) -> CliffordTableau:
        """
        A tableau that turns |0...0> into a state with the given stabilizers.

        z_output(k) is the k-th stabilizer that is independent of those before it, with its phase.

        Args:
            stabilizers (PauliString or sequence of PauliString): Strings P with P|state> = |state>.  Shorter
                ones get the identity at the end.
            allow_redundant (bool): Skip a string that is a product of others.
            allow_underconstrained (bool): Accept fewer than n independent ones, and choose the rest.
            num_qudits, dimension (int): By default those of the strings.

        Raises:
            ValueError: If two strings do not commute, no state has them all, or the two options do not allow
                what is there.  The message names the strings.
        """
        module = _backend._choose(_BACKEND)
        if (module is not None and type(stabilizers) is PauliString and stabilizers.dimension == 2
                and num_qudits is None and dimension in (None, 2) and stabilizers.shape == (len(stabilizers),)):
            # The usual case in one call.  Whatever it refuses goes on below.
            n = len(stabilizers)
            bits, phases = cls._new_block(n)
            if module.tableau_from_stabilizers(*stabilizers._as_words(), stabilizers.phase, n, bits, phases,
                                               _backend.native_isa()):
                return cls._of_block(bits, phases, n)
        strings = _checked_stabilizers(stabilizers, num_qudits, dimension)
        if module is not None:
            made = cls._from_stabilizers_native(module, strings, allow_redundant, allow_underconstrained)
            if made is not None:
                return made
        circuit, kept = _state_circuit(strings, allow_redundant, allow_underconstrained)
        made = cls.from_circuit(circuit)
        return cls._with_stabilizers(made.xs, made.zs, strings.phase[kept])

    @classmethod
    def _with_stabilizers(cls, xs, zs, phase):
        """
        The labels of xs and zs, with these phases for the first ones of zs and Weyl phases 0 for all others.  A
        Pauli in front of the circuit sets the phases.
        """
        q = zs.dimension
        phases = zs._weyl_offset()
        phases[:len(phase)] = phase
        return cls._of(xs.times_phase(-xs.weyl_phase), zs.times_phase(phases - zs.phase))

    @classmethod
    def _from_stabilizers_native(cls, module, strings, allow_redundant, allow_underconstrained):
        """from_stabilizers in C++, or None if it has to refuse them, for the message."""
        q, n, k = strings.dimension, len(strings), strings.shape[0]
        kept = np.empty(n, dtype=np.int64)
        if q == 2:
            x, z = (part.copy() for part in strings._as_words())
        else:
            kind = np.uint16 if q < 2 ** 15 else np.uint32
            x, z = np.array(strings.x, dtype=kind, order="C"), np.array(strings.z, dtype=kind, order="C")
        tx, tz = np.empty((2, 2 * n, x.shape[1]), dtype=x.dtype)
        found, clash = module.stabilizer_tableau(x, z, kept, tx, tz, n, q, _backend.native_isa())
        if clash >= 0 or (found < k and not allow_redundant) or (found < n and not allow_underconstrained):
            return None
        zeros = np.zeros(n, dtype=np.int64)
        if q == 2:
            xs, zs = (PauliString._of_words(tx[part], tz[part], zeros, n) for part in (slice(0, n), slice(n, 2 * n)))
        else:
            xs, zs = (PauliString._of(tx[part].astype(np.int64), tz[part].astype(np.int64), zeros, q)
                      for part in (slice(0, n), slice(n, 2 * n)))
        kept = kept[:found]
        made = cls._with_stabilizers(xs, zs, strings.phase[kept])
        if found < k:
            # The others are products of these.  z holds the powers.
            others = np.setdiff1d(np.arange(k), kept)
            none = np.zeros(len(others), dtype=np.int64)
            powers = PauliString._of_words(np.zeros_like(z[others]), z[others], none, n) if q == 2 else \
                PauliString._of(np.zeros((len(others), n), dtype=np.int64), z[others].astype(np.int64), none, q)
            if not same_array(made(powers).phase, strings.phase[others]):
                return None
        return made

    @classmethod
    def random(cls, num_qudits: int, dimension: int = 2, *, rng=None) -> CliffordTableau:
        """
        A uniform Clifford operation: the images are drawn one after the other among those that commute as
        they should.
        """
        rng = np.random.default_rng(rng)
        q, n = check_dimension(dimension), num_qudits
        made = cls(n, q)
        # X_0 -> a uniform string that is not the identity, and Z_0 -> a uniform one with the right commutator.
        # What is left is an operation on n - 1 qudits, so U is a product of n such steps, the last one first.
        for i in range(n):
            while True:
                x, z = np.zeros((2, 2, n), dtype=np.int64)
                x[:, i:], z[:, i:] = rng.integers(q, size=(2, 2, n - i))
                pair = PauliString(x, z, q)
                c = int(pair.row(1).commutator(pair.row(0)))
                if c:
                    break
            z_image = pair.row(1) ** pow(c, -1, q)
            work = _Elimination(np.stack([x[0], z_image.x]), np.stack([z[0], z_image.z]), q)
            work.to_x(0, i)
            work.hadamard(i, inverse=True)
            work.to_x(1, i)
            work.hadamard(i)
            made = cls.from_circuit(work.inverse_circuit(n)).then(made)
        phases = rng.integers(q, size=(2, n)) * (2 if q == 2 else 1)
        return cls._of(made.xs.times_phase(phases[0]), made.zs.times_phase(phases[1]))

    # ----------------------------------------------------------------------------------------
    # Using tableaus

    def x_output(self, k: int) -> PauliString:
        """U X_k U^dagger."""
        return self.xs.row(int(k))

    def z_output(self, k: int) -> PauliString:
        """U Z_k U^dagger."""
        return self.zs.row(int(k))

    def y_output(self, k: int) -> PauliString:
        """U W U^dagger for the Weyl operator W of X_k and Z_k, which is Y_k at q = 2."""
        return self(self._generator(k, 1, 1))

    def inverse_x_output(self, k: int) -> PauliString:
        """U^dagger X_k U, without the rest of the inverse."""
        return self._inverse_output(k, 1, 0)

    def inverse_y_output(self, k: int) -> PauliString:
        """U^dagger W U for the W of `y_output`."""
        return self._inverse_output(k, 1, 1)

    def inverse_z_output(self, k: int) -> PauliString:
        """U^dagger Z_k U."""
        return self._inverse_output(k, 0, 1)

    def _generator(self, k, x, z):
        n, k = len(self), int(k)
        if not -n <= k < n:
            raise IndexError(f"qudit {k} is not one of {n}.")
        return PauliString.from_factors({k % n: (x, z)}, self.dimension, n)

    def _inverse_output(self, k, x, z):
        q, wanted = self.dimension, self._generator(k, x, z)
        k = int(k)
        # The columns of the inverse, as in `inverse`.
        xs, zs = self.xs, self.zs
        bare = PauliString((x * zs.z[:, k] - z * zs.x[:, k]) % q, (z * xs.x[:, k] - x * xs.z[:, k]) % q, q)
        return bare.times_phase(wanted.phase - self(bare).phase)

    def to_stabilizers(self) -> PauliString:
        """The n stabilizers of U|0...0>, the images of Z_0, Z_1, ..."""
        return self.zs

    def __call__(self, strings: PauliString) -> PauliString:
        """U P U^dagger for a string or an array of them."""
        v = strings._read()
        if v.dimension != self.dimension or v.shape[-1] != len(self):
            PauliString._holding(v)._match(self.xs)         # which names what differs
        q, n = self.dimension, len(self)
        if q > 2:
            # Weyl operators go to Weyl operators, and their phases are linear in the labels.
            m = np.concatenate([v.x, v.z], axis=-1).reshape(math.prod(v.shape[:-1]), 2 * n)
            labels = matmul(m, np.block([[self.xs.x, self.xs.z], [self.zs.x, self.zs.z]]), q)
            phase = dot(m, np.concatenate([self.xs.weyl_phase, self.zs.weyl_phase]), q)
            x, z = (part.reshape(v.shape[:-1] + (n,)) for part in (labels[:, :n], labels[:, n:]))
            bare = PauliString._of(x, z, np.zeros(v.shape[:-1], dtype=np.int64), q)
            return bare.times_phase(bare._weyl_offset() + v.weyl_phase() + phase.reshape(v.shape[:-1]))
        module = _backend._choose(_BACKEND)
        if module is not None:
            rows = v if len(v.shape) == 2 else PauliString._of(
                *(part.reshape(math.prod(v.shape[:-1]), n) for part in (v.x, v.z)),
                v.phase.reshape(-1), 2)._read()
            made = self._products_native(module, rows)
            return made if rows is v else PauliString._of(
                made.x.reshape(v.x.shape), made.z.reshape(v.x.shape), made.phase.reshape(v.shape[:-1]), 2)
        order = v.phase_order
        rows_x, rows_z = np.concatenate([self.xs.x, self.zs.x]), np.concatenate([self.xs.z, self.zs.z])
        phases = np.concatenate([self.xs.phase, self.zs.phase])
        m = np.concatenate([v.x, v.z], axis=-1).reshape(math.prod(v.shape[:-1]), 2 * n)
        # The product of R_0^m0 R_1^m1 ... for the rows R: each power, and w^(z x) for each pair in order.
        pairs = np.triu(matmul(rows_z, rows_x.T, q), 1)
        phase = m * phases % order
        phase = phase.sum(axis=1) + order // q * (dot(matmul(m, pairs, q), m, q)
                                                  + dot(m * (m - 1) // 2 % q, dot(rows_x, rows_z, q), q))
        phase = (v.phase.reshape(-1) + phase) % order
        x, z = matmul(m, rows_x, q), matmul(m, rows_z, q)
        return PauliString._of(x.reshape(v.x.shape), z.reshape(v.x.shape), phase.reshape(v.shape[:-1]), q)

    def _products_native(self, module, rows):
        """__call__ of the value of a one-axis array of strings at q = 2, in the extension."""
        images, phases = self._as_block()
        (mx, mz), phase = rows.as_words(), rows.phase.astype(np.uint8)
        x, z = np.empty((2, *mx.shape), dtype=np.uint64)
        module.pauli_products_qubits(mx, mz, images[0], images[1], phases, len(self), x, z, phase, _backend.native_isa())
        return PauliString._of_words(x, z, phase, len(self))

    def then(self, second: CliffordTableau) -> CliffordTableau:
        """The operation V U for the operation V = second."""
        module = _backend._choose(_BACKEND) if self.dimension == 2 == second.dimension else None
        if module is not None and self.num_qudits == second.num_qudits:
            n = self.num_qudits
            bits, phases = self._new_block(n)
            module.tableau_then(*self._as_block(), *second._as_block(), n, bits, phases, _backend.native_isa())
            return self._of_block(bits, phases, n)
        return self._of(second(self.xs), second(self.zs))

    def __mul__(self, other) -> CliffordTableau:
        """The operator product: self after other."""
        return other.then(self) if isinstance(other, CliffordTableau) else NotImplemented

    def __add__(self, other) -> CliffordTableau:
        """The operation on both sets of qudits, those of `other` after those of self."""
        if not isinstance(other, CliffordTableau):
            return NotImplemented
        q, n, m = self.dimension, len(self), len(other)
        left, right = PauliString.identity(n, q, (m,)), PauliString.identity(m, q, (n,))
        parts = [(ours + right, left + theirs) for ours, theirs in ((self.xs, other.xs), (self.zs, other.zs))]
        return self._of(*(PauliString._of(*(np.concatenate(pair) for pair in
                                            ((a.x, b.x), (a.z, b.z), (a.phase, b.phase))), q) for a, b in parts))

    def __pow__(self, exponent: int) -> CliffordTableau:
        """U^exponent, for negative exponents a power of the inverse."""
        exponent = operator.index(exponent)
        base = self if exponent >= 0 else self.inverse()
        made, exponent = CliffordTableau(len(self), self.dimension), abs(exponent)
        while exponent:
            if exponent & 1:
                made = made.then(base)
            exponent >>= 1
            if exponent:
                base = base.then(base)
        return made

    def copy(self) -> CliffordTableau:
        """A tableau that `append` and `prepend` on this one do not change."""
        made = object.__new__(CliffordTableau)
        made.__dict__.update(self.__dict__)
        return made

    def _targets(self, gate, targets):
        if gate.dimension != self.dimension:
            raise ValueError(f"tableaus of dimension {self.dimension} and {gate.dimension} do not go together.")
        n, targets = len(self), [operator.index(k) for k in targets]
        if len(targets) != len(gate) or len(set(targets)) != len(targets):
            raise ValueError(f"an operation on {len(gate)} qudits needs as many different targets, not {targets}.")
        for k in targets:
            if not 0 <= k < n:
                raise IndexError(f"qudit {k} is not one of {n}.")
        return targets

    def append(self, gate: CliffordTableau, targets) -> None:
        """Changes U to `gate` on the qudits `targets` after U."""
        targets, q = self._targets(gate, targets), self.dimension
        rows = []
        for old in (self.xs, self.zs):
            x, z = old.x.copy(), old.z.copy()
            # X^x Z^z is the product of its parts on the targets and on the rest, with no phase.
            new = gate(PauliString(x[:, targets], z[:, targets], q))
            x[:, targets], z[:, targets] = new.x, new.z
            rows.append(PauliString(x, z, q, old.phase + new.phase))
        self._set(*rows)

    def prepend(self, gate: CliffordTableau, targets) -> None:
        """Changes U to `gate` on the qudits `targets` before U."""
        targets, q, n = self._targets(gate, targets), self.dimension, len(self)
        rows = []
        for old, part in ((self.xs, gate.xs), (self.zs, gate.zs)):
            x, z = np.zeros((2, len(targets), n), dtype=np.int64)
            x[:, targets], z[:, targets] = part.x, part.z
            new = self(PauliString(x, z, q, part.phase))
            whole = old.x.copy(), old.z.copy(), old.phase.copy()
            for array, value in zip(whole, (new.x, new.z, new.phase)):
                array[targets] = value
            rows.append(PauliString._of(*whole, q))
        self._set(*rows)

    @classmethod
    def iter_all(cls, num_qudits: int, dimension: int = 2, *, unsigned: bool = False):
        """
        Every Clifford operation on n qudits once, one at a time.

        Args:
            num_qudits, dimension (int): n and q.  There are q^(n^2 + 2 n) (q^2 - 1) (q^4 - 1) ... (q^(2 n) - 1).
            unsigned (bool): Only those whose images are Weyl operators without a phase, one in q^(2 n).

        Raises:
            ValueError: If q^(2 n) is above 2^20, which nobody could wait for.
        """
        q, n = check_dimension(dimension), operator.index(num_qudits)
        if n < 0 or q ** (2 * n) > 1 << 20:
            raise ValueError(f"there are too many operations on {n} qudits of dimension {q} to go through.")
        return cls._all(n, q, unsigned)

    @classmethod
    def _all(cls, n, q, unsigned):
        labels = np.indices((q,) * (2 * n), dtype=np.int64).reshape(2 * n, q ** (2 * n)).T
        unit = 2 if q == 2 else 1

        def commutators(rows, one):
            return (dot(rows[:, n:], one[:n], q) - dot(rows[:, :n], one[n:], q)) % q

        def pairs(rows, chosen):
            """Fills in the images of one generator pair after the other from the labels that commute with the others."""
            if len(chosen) == 2 * n:
                yield np.array(chosen, dtype=np.int64).reshape(2 * n, 2 * n)
                return
            for x_image in rows[rows.any(axis=1)]:
                c = commutators(rows, x_image)
                left = rows[c == 0]
                for z_image in rows[c == 1]:
                    yield from pairs(left[commutators(left, z_image) == 0], [*chosen, x_image, z_image])

        for made in pairs(labels, []):
            xs, zs = (PauliString.weyl(made[k::2, :n], made[k::2, n:], q) for k in (0, 1))
            for phases in [(0,) * (2 * n)] if unsigned else itertools.product(range(0, unit * q, unit), repeat=2 * n):
                yield cls._of(xs.times_phase(phases[:n]), zs.times_phase(phases[n:]))

    @classmethod
    def from_pauli_string(cls, string: PauliString) -> CliffordTableau:
        """Conjugation by a Pauli string.  Its phase does not matter."""
        string._single("from_pauli_string")
        made = cls(len(string), string.dimension)
        unit = 2 if string.dimension == 2 else 1
        return cls._of(*(part.times_phase(unit * string.commutator(part)) for part in (made.xs, made.zs)))

    def to_pauli_string(self) -> PauliString:
        """The Weyl operator that acts as U.  Raises ValueError if U is not a Pauli string."""
        n, q = len(self), self.dimension
        plain = CliffordTableau(n, q)
        if not all(same_array(a.x, b.x) and same_array(a.z, b.z)
                   for a, b in ((self.xs, plain.xs), (self.zs, plain.zs))):
            raise ValueError("the operation is not a Pauli string.")
        unit = 2 if q == 2 else 1
        return PauliString.weyl(-(self.zs.phase // unit) % q, self.xs.phase // unit % q, q)

    def inverse(self) -> CliffordTableau:
        """The operation U^dagger."""
        q, n = self.dimension, len(self)
        # The labels: the inverse of a symplectic matrix [[a, b], [c, d]] is [[d^T, -b^T], [-c^T, a^T]].
        if q > 2:
            xs, zs = PauliString.weyl(self.zs.z.T, -self.xs.z.T, q), PauliString.weyl(-self.zs.x.T, self.xs.x.T, q)
            # U takes each of these to its generator times w to the power that is linear in its labels.
            phases = [(dot(part.x, self.xs.weyl_phase, q) + dot(part.z, self.zs.weyl_phase, q)) % q
                      for part in (xs, zs)]
            return self._of(xs.times_phase(-phases[0]), zs.times_phase(-phases[1]))
        module = _backend._choose(_BACKEND)
        if module is not None:
            bits, phases = self._new_block(n)
            module.tableau_inverse(*self._as_block(), n, bits, phases, _backend.native_isa())
            return self._of_block(bits, phases, n)
        xs, zs = PauliString(self.zs.z.T, self.xs.z.T), PauliString(self.zs.x.T, self.xs.x.T)
        # U takes each of these to its generator, up to the phase that they need.
        return self._of(xs.times_phase(-self(xs).phase), zs.times_phase(-self(zs).phase))

    def to_circuit(self) -> Circuit:
        """
        A circuit of H, P, CNOT, SWAP, MUL (and their inverses), X and Z with this tableau.  It has O(n^2) gates.
        """
        q, n = self.dimension, len(self)
        work = _Elimination(np.concatenate([self.xs.x, self.zs.x]), np.concatenate([self.xs.z, self.zs.z]), q)
        for i in range(n):
            work.to_x(i, i)
            if work.x[n + i, i:].any() or work.z[n + i, i + 1:].any():
                work.hadamard(i, inverse=True)
                work.to_x(n + i, i)
                work.hadamard(i)
        circuit = work.inverse_circuit(n)
        made = self.from_circuit(circuit)
        return _with_phases(circuit, self.xs.phase - made.xs.phase, self.zs.phase - made.zs.phase)

    def to_state(self) -> ExtendedTableau:
        """The state U|0...0> for sdim's tableau simulator."""
        xs, zs = self.xs, self.zs
        blocks = {name: np.array(value.T, order="C") for name, value in
                  (("phase_vector", zs.phase), ("z_block", zs.z), ("x_block", zs.x),
                   ("destab_phase_vector", xs.phase), ("destab_z_block", xs.z), ("destab_x_block", xs.x))}
        return ExtendedTableau(len(self), self.dimension, **blocks)

    @classmethod
    def from_state(cls, state: ExtendedTableau) -> CliffordTableau:
        """A tableau U with U|0...0> the state."""
        q = check_dimension(state.dimension)
        return cls._of(PauliString(state.destab_x_block.T, state.destab_z_block.T, q, state.destab_phase_vector),
                       PauliString(state.x_block.T, state.z_block.T, q, state.phase_vector))


def _with_phases(circuit, x_phase, z_phase):
    """The circuit with the Pauli in front that multiplies the images of X_i and Z_i by zeta to these powers."""
    q = circuit.dimension
    unit = 2 if q == 2 else 1
    made = Circuit(circuit.num_qudits, q)
    # Z^k takes X to w^k X, and X^k takes Z to w^-k Z.
    for name, powers in (("Z", x_phase // unit % q), ("X", -(z_phase // unit) % q)):
        for a, k in enumerate(powers.tolist()):
            if k == 0:
                continue
            if k in (1, q - 1):
                made.add_gate(name if k == 1 else name + "_INV", a)
                continue
            # MUL c takes X to X^c and Z to Z^(1 / c).
            c = pow(k, -1, q) if name == "X" else k
            made.add_gate("MUL", a, a=c)
            made.add_gate(name, a)
            made.add_gate("MUL", a, a=pow(c, -1, q))
    return made + circuit


def _as_array(strings) -> PauliString:
    if isinstance(strings, PauliString):
        if len(strings.shape) != 1:
            raise ValueError("this takes an array of strings with one axis.")
        return strings
    return PauliString.stack(strings)


def _check_order(strings, name):
    """Refuses a string whose q-th power is not 1, which has no eigenvalue 1: +-i at q = 2."""
    if strings.dimension == 2:
        wrong = np.flatnonzero(strings.weyl_phase & 1)
        if len(wrong):
            k = int(wrong[0])
            raise ValueError(f"{name(k)}, {strings.row(k)}, has an imaginary sign.")


def _checked_stabilizers(stabilizers, num_qudits, dimension) -> PauliString:
    """The stabilizers as one array, on num_qudits qudits."""
    if not isinstance(stabilizers, PauliString):
        stabilizers = PauliString.stack(stabilizers, dimension=dimension, num_qudits=num_qudits)
    strings = _as_array(stabilizers)
    q, n = strings.dimension, len(strings)
    if dimension not in (None, q):
        raise ValueError(f"the stabilizers have dimension {q}, not {dimension}.")
    if num_qudits is not None and num_qudits != n:
        if num_qudits < n:
            raise ValueError(f"the stabilizers have {n} qudits, more than {num_qudits}.")
        strings, n = strings + PauliString.identity(num_qudits - n, q), num_qudits
    _check_order(strings, lambda k: f"stabilizer {k}")
    return strings


def _state_circuit(strings, allow_redundant, allow_underconstrained):
    """(circuit, kept): the independent strings, and a circuit that takes Z_k to the k-th, up to a phase."""
    q, n = strings.dimension, len(strings)
    wrong = np.argwhere(np.triu(strings.commutators()))
    if len(wrong):
        i, j = wrong[0].tolist()
        raise ValueError(f"stabilizers {i} and {j}, {strings.row(i)} and {strings.row(j)}, do not commute.")
    work = _Elimination(strings.x, strings.z, q)
    kept = []
    for k in range(strings.shape[0]):
        i = len(kept)
        if i < n and work.to_x(k, i):
            work.hadamard(i)            # X -> Z
            # The row is Z_i now, and maybe earlier Z_a, which CNOT a -> i takes away: z_a - z_i.
            before = np.flatnonzero(work.z[k, :i])
            for a in before.tolist():
                power = int(work.z[k, a])
                work.x[:, i] = (work.x[:, i] + power * work.x[:, a]) % q
                work.z[:, a] = (work.z[:, a] - power * work.z[:, i]) % q
                work._scaled(a, power, ("CNOT", a, i))
            kept.append(k)
            continue
        # A product of the strings before it, up to a phase.
        powers = work.z[k, :i]
        used = np.flatnonzero(powers)
        product = (strings.row(np.array(kept, dtype=np.int64)[used]) ** powers[used]).product()
        names = " * ".join(f"{kept[a]}" + (f"^{powers[a]}" if powers[a] != 1 else "") for a in used.tolist())
        if not same_array(product.phase, strings.phase[k]):
            what = f"the product of stabilizers {names} is {product}" if len(used) else "the identity has no other sign"
            raise ValueError(f"no state has all these stabilizers: stabilizer {k} is {strings.row(k)}, and {what}.")
        if not allow_redundant:
            what = f"the product of stabilizers {names}" if len(used) else "the identity"
            raise ValueError(f"stabilizer {k}, {strings.row(k)}, is {what}.  Pass allow_redundant=True to skip it.")
    if len(kept) < n and not allow_underconstrained:
        raise ValueError(f"{len(kept)} independent stabilizers do not fix a state of {n} qudits.  Pass "
                         "allow_underconstrained=True to choose the others.")
    return work.inverse_circuit(n), np.array(kept, dtype=np.int64)


# --------------------------------------------------------------------------------------------
# States of the tableau simulator


def state_from_stabilizers(stabilizers, **options) -> ExtendedTableau:
    """
    The state with the given stabilizers, for sdim's tableau simulator, as an initial tableau for example.  Takes
    the options of CliffordTableau.from_stabilizers and raises its errors.
    """
    return CliffordTableau.from_stabilizers(stabilizers, **options).to_state()


def postselect_observable(state: ExtendedTableau, observable: PauliString, value: int = 0) -> None:
    """
    Projects a state onto observable = w^value, as if a measurement of the observable had given `value`.

    Args:
        state (ExtendedTableau): Changed in place, and left as it is on an error.
        observable (PauliString): One string with an eigenvalue 1 (at q = 2 a sign + or -).
        value (int): In [0, q).  At q = 2, 1 is Stim's desired_value=True, the eigenvalue -1.

    Raises:
        ValueError: If the state gives another value for certain, or value or observable are not allowed.
    """
    observable = observable._now()
    observable._single("postselect_observable")
    q, value = state.dimension, int(value)
    if not 0 <= value < q:
        raise ValueError(f"value must be in [0, {q}), not {value}.")
    tableau = CliffordTableau.from_state(state)
    observable._match(tableau.xs)
    _check_order(PauliString.stack([observable]), lambda k: "the observable")
    xs, zs = tableau.xs, tableau.zs
    residues = zs.commutator(observable)
    used = np.flatnonzero(residues)
    unit = 2 if q == 2 else 1
    if not len(used):
        # The observable is a product of stabilizers, with the powers from the destabilizers: Z_i^m X_i = w^m X_i Z_i^m.
        powers = observable.commutator(xs)
        phase = observable.phase - (zs ** powers).product().phase
        found = int(phase) % observable.phase_order // unit
        if found != value:
            raise ValueError(f"the observable {observable} has the value {found} in this state for certain, so it "
                             f"cannot be {value}.")
        return
    p = int(used[0])
    to_one = pow(int(residues[p]), -1, q)
    pivot = zs.row(p)
    # Every other generator gets the power of the pivot that makes it commute with the observable.
    zs = zs * pivot ** (-residues * to_one % q)
    xs = xs * pivot ** (-xs.commutator(observable) * to_one % q)
    # The observable is the new stabilizer.  Its destabilizer is the power of the pivot with
    # observable * destabilizer = w destabilizer * observable.
    new = observable.times_phase(-value * unit), pivot ** (-to_one)
    for blocks, rows, one in ((("x_block", "z_block", "phase_vector"), zs, new[0]),
                              (("destab_x_block", "destab_z_block", "destab_phase_vector"), xs, new[1])):
        for name, part, row in zip(blocks, (rows.x, rows.z, rows.phase), (one.x, one.z, one.phase)):
            part = part.copy()
            part[p] = row
            setattr(state, name, np.array(part.T, order="C"))


def postselect(state: ExtendedTableau, qudits, value: int = 0) -> None:
    """
    Projects qudits of a state onto |value>, as if M had given this value on each.

    Args:
        state (ExtendedTableau): Changed in place, and left as it is on an error.
        qudits (int or sequence of int): Which.
        value (int): In [0, q).

    Raises:
        ValueError: If that cannot happen, naming the first qudit that has another value.
        IndexError: If there is no such qudit.
    """
    n, q = state.num_qudits, check_dimension(state.dimension)
    names = ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector")
    before = {name: getattr(state, name) for name in names}
    try:
        for qudit in np.atleast_1d(qudits).tolist():
            if not -n <= qudit < n:
                raise IndexError(f"qudit {qudit} is not one of {n}.")
            z = np.zeros(n, dtype=np.int64)
            z[qudit] = 1
            postselect_observable(state, PauliString(0 * z, z, q), value)
    except (ValueError, IndexError):
        for name, array in before.items():
            setattr(state, name, array)
        raise


def _set_state(state: ExtendedTableau, tableau: CliffordTableau) -> None:
    for names, rows in ((("x_block", "z_block", "phase_vector"), tableau.zs),
                        (("destab_x_block", "destab_z_block", "destab_phase_vector"), tableau.xs)):
        for name, part in zip(names, (rows.x, rows.z, rows.phase)):
            setattr(state, name, np.array(part.T, order="C"))


def _checked_state(state: ExtendedTableau, dimension: int) -> None:
    if state.dimension != dimension:
        raise ValueError(f"the state has dimension {state.dimension}, not {dimension}.")


def current_inverse_tableau(state: ExtendedTableau) -> CliffordTableau:
    """U^dagger for an operation U with U|0...0> the state."""
    return CliffordTableau.from_state(state).inverse()


def set_inverse_tableau(state: ExtendedTableau, inverse: CliffordTableau) -> None:
    """Changes the state to U|0...0> for inverse = U^dagger.  Qudits after those of the tableau are then in |0>."""
    _checked_state(state, inverse.dimension)
    more = state.num_qudits - len(inverse)
    if more < 0:
        raise ValueError(f"a tableau of {len(inverse)} qudits does not fit a state of {state.num_qudits}.")
    _set_state(state, inverse.inverse() + CliffordTableau(more, state.dimension))


def do_tableau(state: ExtendedTableau, tableau: CliffordTableau, targets) -> None:
    """Applies an operation to the qudits `targets` of a state."""
    _checked_state(state, tableau.dimension)
    made = CliffordTableau.from_state(state)
    made.append(tableau, targets)
    _set_state(state, made)


def measure_kickback(state: ExtendedTableau, qudit: int) -> tuple:
    """
    Measures a qudit.  Returns its value and None, or for a random value a Pauli string K without a phase: K takes the
    state after the measurement to the one with the value + 1 (mod q), and the other values come from its powers.
    """
    n, qudit = state.num_qudits, operator.index(qudit)
    if not 0 <= qudit < n:
        raise IndexError(f"qudit {qudit} is not one of {n}.")
    q = check_dimension(state.dimension)
    powers = np.asarray(state.x_block)[qudit] % q
    kick = None
    if powers.any():
        # A stabilizer of the state before that moves the qudit commutes with all other stabilizers of the state after.
        p = int(np.flatnonzero(powers)[0])
        by = pow(int(powers[p]), -1, q)
        x, z = (np.asarray(block)[:, p].astype(np.int64) % q * by % q for block in (state.x_block, state.z_block))
        kick = PauliString.weyl(x, z, q)
    return state.measure(qudit).measurement_value, kick
