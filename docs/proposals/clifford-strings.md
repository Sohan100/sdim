# Proposed names for Clifford strings, Pauli strings and tableaus

None of this is public yet. The code is in modules whose names start with an underscore, and
`sdim/__init__.py` does not export it. This page lists the names for the owner to decide on. The
examples import from the private modules, so they run today.

q is the prime qudit dimension, below $2^{31}$. A composite q raises a `ValueError` everywhere here.
Names that Stim has mean at q = 2 what they mean in Stim. A Pauli on one qudit is Stim's code
0, 1, 2, 3 for I, X, Y, Z at q = 2. At odd q there are $q^2$ of them with no order of letters, so it
is the label $(x, z)$.

## CliffordString

One Clifford operation for each of n qudits, each up to its global phase. The operation is a matrix
$\begin{pmatrix} a & b \\ c & d \end{pmatrix}$ of $SL(2, \mathbb{Z}_q)$ and two phases r, s with

$$U X U^\dagger = \omega^r W(a, c), \qquad U Z U^\dagger = \omega^s W(b, d),$$

where $\omega = e^{2 \pi i / q}$ and $W$ is the Weyl operator.

- Made from a length, names (`"H,S,I"`), a `PauliString`, a circuit of one-qudit gates, a list of
  names and one-qudit tableaus, or with `random` and `all_cliffords_string`.
- `a * b` (b acts first), `**`, `inverse`, `+` (join), `a * 3` (repeat), slices, item assignment,
  `x_outputs`, `y_outputs`, `z_outputs`, `to_tableau`, `to_circuit`.
- At q = 2 the names are Stim's. At odd q an operation with no gate name is written as its images.

```python
from sdim._clifford_string import CliffordString

a = CliffordString("H,S,I")
assert str(a * a) == "I,Z,I" and a ** -1 * a == CliffordString(3)
assert eval(repr(a)) == a

b = CliffordString("H,P", 3)
assert str(b * 2) == "H,P,H,P" and len(b + b) == 4
```

## Strings shared between threads

A `PauliString` or `CliffordString` that one thread writes and others read stays one string: a read sees
it before or after a write. With the C++ extension two writers lose no write. Without it, two writes at
the same moment may lose one of them. A long write, such as a slice of a long string, starts again when
another write comes first, so beside a thread that writes without a pause it may take very long or not
end.

This costs time in two places. The first read of `x` or `phase` of a new string, and
`CliffordString.random`, take 0.1 to 0.25 µs longer than before.

## PauliString

The class is older than this page. These are the new operations.

- `p[k]` is one qudit's Pauli and `p[1:4]` a slice without a phase. `p[k] = v` takes a letter, a
  label or at q = 2 a code, and keeps the sign in front of the letters.
- A complex power of $i$ (q = 2) or $\omega$ multiplies or divides: `-p`, `1j * p`, `p / w`. A number
  of type `int` that is not negative repeats the string, as in Stim.
- `*=`, `/=` and `+=` change a single string in place. An array of strings is never changed.
- `from_codes` takes codes 0 to 3 at q = 2 and labels at odd q. `from_unitary_matrix` recognizes a
  Pauli string's matrix. `extended_product` returns `(1, a * b)`, as Stim 1.16 does.
- `iter_all` lists Pauli strings by weight, and `is_hermitian` tells whether a string is its own
  adjoint.

```python
from sdim._pauli_string import PauliString

p = PauliString.from_text("XYZ")
assert p[1] == 2 and str(p[1:]) == "+YZ" and str(1j * p) == "+iXYZ"
p[0] = "Z"
p /= -1
assert str(p) == "-ZYZ"
assert PauliString.from_codes([1, 2, 3]) == PauliString.from_text("XYZ")
assert PauliString.from_codes([[1, 0], [2, 1]], 3)[1] == (2, 1)
```

## CliffordTableau

- `a + b` and `a += b` are the direct sum, `a ** k` takes any integer, `append` and `prepend` apply a
  tableau to some qudits.
- `y_output`, `inverse_x_output`, `inverse_y_output`, `inverse_z_output` give one image without the
  whole inverse, `inverse_*_output_pauli(input, output)` one Pauli of it, and `x_sign`, `y_sign`,
  `z_sign` the sign of an image.
- `iter_all(n, q)` goes through every Clifford once, lazily. `from_pauli_string`,
  `to_pauli_string` and `from_state_vector(vector, dimension=q, endian=...)`.

```python
from sdim._clifford_tableau import CliffordTableau

t = CliffordTableau.random(2, 3, rng=1)
assert (t + t) ** -1 == t.inverse() + t.inverse()
assert t.inverse_x_output_pauli(0, 1) == t.inverse().x_output(0)[1]
psi = [1, 0, 0, 1]
bell = CliffordTableau.from_state_vector(psi, endian="little")
assert str(bell.z_output(0)) in ("+XX", "+ZZ")
assert sum(1 for _ in CliffordTableau.iter_all(1)) == 24
```

## States of the tableau simulator

Functions on an `ExtendedTableau`, under the names of Stim's `TableauSimulator` methods:
`current_inverse_tableau`, `set_inverse_tableau`, `do_tableau`, `measure_kickback` and
`set_state_from_state_vector`.

```python
from sdim._clifford_tableau import current_inverse_tableau, do_tableau
from sdim._tableau_entries import set_state_from_state_vector
from sdim.tableau.tableau_prime import default_extended_tableau

state = default_extended_tableau(1, 2)
set_state_from_state_vector(state, [1, 0, 0, 1], endian="little")
assert state.num_qudits == 2
do_tableau(state, CliffordTableau(1), [0])
assert len(current_inverse_tableau(state)) == 2
```

## Probabilities of outcomes

`outcome_probabilities(state, observables, values)` gives for each Pauli string the probability that
measuring it alone gives the eigenvalue $\omega^v$. It is 0, $1/q$ or 1.
`joint_probability(state, observables, values)` measures them one after the other.

```python
from sdim._outcome_probability import joint_probability, outcome_probabilities

zz = PauliString.from_text(["Z_", "_Z"])
assert outcome_probabilities(bell, zz).tolist() == [0.5, 0.5]
assert joint_probability(bell, zz, [1, 1]) == 0.5 and joint_probability(bell, zz, [0, 1]) == 0.0
```

## RandomGates

Random Clifford gates that are made while they are used, so a circuit of any length takes no memory.
Equal seeds give equal gates on every platform.

```python
from sdim._random_gates import RandomGates

gates = RandomGates(4, 100_000, 3, seed=7)
p = PauliString.random(4, 3, rng=0)
assert gates.conjugate(gates.conjugate(p), inverse=True) == p
assert len(list(RandomGates(2, 5, seed=1))) == 5
```
