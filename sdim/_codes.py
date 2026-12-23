"""
Memory experiments of code circuits, as `stim.Circuit.generated` builds them, at every prime q.

`generated` takes Stim's code task names and noise arguments:

- ``repetition_code:memory``
- ``surface_code:rotated_memory_z`` and ``surface_code:rotated_memory_x``
- ``surface_code:unrotated_memory_z`` and ``surface_code:unrotated_memory_x``
- ``color_code:memory_xyz``

At q = 2 the circuit has Stim's qubits, detector order, observable and coordinates, and each qubit
meets its gates in Stim's order in every layer (the gates between two TICKs). The order of the gates
of different qubits within a layer differs, so the text is not Stim's text. The detector error model
is that of Stim's circuit.

The colour code's final measurement differs when rounds % 3 != 0. Stim changes the basis of that
measurement, and this circuit applies the data gate (-rounds) % 3 more times, without noise, and
then measures M. The error models are still equal.

## Signs at q > 2

CNOT is the SUM gate |a, b> -> |a, a + b>, CNOT_INV subtracts, and a check is a product of powers of
X or of Z whose exponents are +1 or -1 (q - 1).

The signs are chosen so that an error on a data qubit changes its two checks of one type by opposite
amounts, +a and -a. A matching decoder relies on this: the changes then add up to zero except at a
boundary.

Repetition code. The checks are Z_a Z_b^-1 for neighbouring data qubits a, b.

Surface codes. An X check is kappa(c) times a product of X on its data, and a Z check has exponent
kappa(c) s(v) on data qubit v. kappa(c) is +1 or -1 on a checkerboard of the checks of one type, so
that two of them which share a data qubit differ. At coordinates (x, y), s(v) is
(-1)^((x + y - 2) / 2) in the rotated code and (-1)^x in the unrotated code. An X check and a Z check
share either no data qubit or two with opposite s, so they commute at every q. An exponent of +1 is
a CNOT and one of -1 a CNOT_INV. The logical operators follow from commuting with the checks of the
other type.

Colour code. Stim's memory applies a gate C of order 3 to every data qubit in each round and measures
the Z product of each face. In the frame of the start of the circuit, round k measures the product
over the face of M_v^k Z, where M_v is the symplectic action of the gate on data qubit v. At q > 2
this works with two gates, one for each sublattice of the honeycomb (A: (x + 2 y) % 3 = 0, B:
(x + 2 y) % 3 = 1, at triangular lattice coordinates (x, y)):

    M_A: Z -> X^-1 Z^-1 -> X     -> Z
    M_B: Z -> X Z^-1    -> X^-1  -> Z

1. M_B is M_A conjugated by X -> X^-1, which reverses the symplectic form. A face has as many A as B
   qubits, and two faces share nothing or one edge (one A and one B qubit). So the checks of all
   faces and all three rounds commute, and the code is the CSS colour code with X exponents -1 on A
   and +1 on B, whose distance is d.
2. I + M + M^2 = 0 for both, so three consecutive measurements of a face add up to a constant (half
   the number of qubits of the face, mod q). This is what the detectors compare.
3. Both gates have order 3 up to a phase. The data is measured after (-rounds) % 3 more
   applications, which reads Z of the start frame.

As in Stim, one measure qubit per face lets errors on it spread along the face, so under circuit
noise the colour code's fault distance is below d (2, 3 and 4 at d = 3, 5 and 7 in Stim).

A wrong measurement result at q > 2 changes each detector that holds it, three of them in the middle
rounds, by the same amount. The amounts do not add up to zero, unlike the two opposite changes of a
data error in the surface and repetition codes, and this is as it should be for detectors that are
sums of three rounds.

In sdim's gates, gate A is H_INV after P_INV and gate B is H after P, both Stim's C_XYZ up to a Pauli
at q = 2, where gate A is used on every data qubit.

## Noise

The four arguments have Stim's meaning at q = 2. At q > 2:

- ``after_clifford_depolarization``: with this probability, a uniformly random non-identity Pauli
  (of the q^2 - 1 after a one-qudit gate, of the q^4 - 1 after a two-qudit gate).
- ``before_round_data_depolarization``: the same, on each data qubit at the start of each round.
- ``before_measure_flip_probability``: with this probability, a shift X^k (Z^k before a measurement
  in the X basis) with k uniform in 1 .. q - 1.
- ``after_reset_flip_probability``: the same shifts after a reset.

## Decoding

At q > 2 use shepherd's "union_find" decoder. Its "pymatching" decoder matches on which detectors
fired and not on their values, and on these circuits its logical error rate grows with the distance.

## Detectors

Detector and observable values are differences from a noiseless reference sample, as in Stim.
"""

from __future__ import annotations

import operator

from .circuit import Circuit
from .gatedata import _is_prime_dimension

_SURFACE_TASKS = {
    "surface_code:rotated_memory_z": (True, "Z"),
    "surface_code:rotated_memory_x": (True, "X"),
    "surface_code:unrotated_memory_z": (False, "Z"),
    "surface_code:unrotated_memory_x": (False, "X"),
}
_TASKS = ("repetition_code:memory", *_SURFACE_TASKS, "color_code:memory_xyz")

# The gates of one application of the colour code's data gate, in order, for sublattices A and B.
_COLOR_GATES = (("P_INV", "H_INV"), ("P", "H"))
# The order in which the colour code's measure qubits meet their data qubits, as offsets in Stim's
# coordinates with x doubled.
_COLOR_DELTAS = ((2, 0), (1, 1), (1, -1), (-2, 0), (-1, 1), (-1, -1))


class _Builder:
    """A circuit being built, with the noise arguments, and the gates that carry their noise."""

    def __init__(self, num_qudits, dimension, noise):
        self.circuit = Circuit(num_qudits, dimension)
        self.add = self.circuit.add_gate
        self.q = dimension
        self.clifford, self.round_data, self.measure_flip, self.reset_flip = noise

    def noise1(self, qubits, channel, prob):
        if prob and qubits:
            self.add("N1", qubits, noise_channel=channel, prob=prob)

    def start_round(self, data):
        self.add("TICK")
        self.noise1(data, "d", self.round_data)

    def one(self, gate, qubits):
        if qubits:
            self.add(gate, qubits)
            self.noise1(qubits, "d", self.clifford)

    def two(self, controls, targets, negated_controls=(), negated_targets=()):
        """One layer of SUM gates, CNOT on the first pairs and CNOT_INV on the others, then their noise."""
        if controls:
            self.add("CNOT", controls, targets)
        if negated_controls:
            self.add("CNOT_INV", negated_controls, negated_targets)
            controls = controls + negated_controls
            targets = targets + negated_targets
        if self.clifford and controls:
            self.add("N2", controls, targets, prob=self.clifford)

    def reset(self, qubits, basis="Z"):
        if not qubits:
            return
        self.add("RESET", qubits)
        if basis == "X":
            self.add("H", qubits)
        self.noise1(qubits, "p" if basis == "X" else "f", self.reset_flip)

    def measure(self, qubits, basis="Z"):
        self.noise1(qubits, "p" if basis == "X" else "f", self.measure_flip)
        self.add("M_X" if basis == "X" else "M", qubits)

    def measure_reset(self, qubits):
        self.measure(qubits)
        self.reset(qubits)

    def detectors(self, expressions):
        add = self.add
        for expression in expressions:
            add("DETECTOR", expr=expression)

    def repeat(self, one_round, times):
        """
        `times` rounds of `one_round`, kept by the circuit as one body with a count. Every record
        lookback in a round is relative, so the body is the same in each round.
        """
        if times > 1:
            operations = self.circuit.__dict__["operations"]
            operations._open_loop(times)
            one_round()
            operations._close_loop()
        elif times:
            one_round()


def _sum(terms):
    """The expression for a sum of (sign, lookback) records, sign being 1 or -1."""
    text = "".join(f"{'-' if sign < 0 else '+'}rec[-{back}]" for sign, back in terms)
    return text[1:] if text.startswith("+") else text


def _repetition(distance, rounds, dimension, noise):
    data = list(range(0, 2 * distance - 1, 2))
    measure = list(range(1, 2 * distance - 1, 2))
    m, n = len(measure), len(data)
    left = [a - 1 for a in measure]
    right = [a + 1 for a in measure]
    b = _Builder(2 * distance - 1, dimension, noise)

    def one_round():
        b.start_round(data)
        b.two(left, measure)
        b.add("TICK")
        if dimension == 2:
            b.two(right, measure)
        else:
            b.two([], [], right, measure)
        b.add("TICK")
        b.measure_reset(measure)

    b.reset(list(range(2 * distance - 1)))
    one_round()
    b.detectors([f"rec[-{m - i}]" for i in range(m)])

    def later_round():
        one_round()
        b.detectors(compare)

    if rounds > 1:
        compare = [f"rec[-{m - i}]-rec[-{2 * m - i}]" for i in range(m)]
        b.repeat(later_round, rounds - 1)
    b.measure(data)
    sign = "+" if dimension == 2 else "-"
    b.detectors([f"rec[-{n - i}]{sign}rec[-{n - i - 1}]-rec[-{n + m - i}]" for i in range(m)])
    b.add("LOGICAL_OBSERVABLE", expr="rec[-1]")

    def info():
        coords = [(float(a), float(t)) for t in range(rounds + 1) for a in measure]
        return {}, coords

    return b.circuit, info


def _surface_layout(distance, rotated):
    """
    The X and Z measure qubits as (x, y, qubit) sorted by (x, y), all of them as (x, y, qubit) in
    qubit order, the data qubits in qubit order, and the order in which each type of measure qubit
    meets its neighbours. A qubit's index is x + (y // 2) (2 d + 1) in the rotated code and
    x + y (2 d - 1) in the unrotated one.
    """
    d = distance
    x_checks, z_checks = [], []
    if rotated:
        width = 2 * d + 1
        data = [x + j * width for j in range(d) for x in range(1, 2 * d, 2)]
        for i in range(d + 1):
            side = i == 0 or i == d
            for j in range(d + 1):
                odd = (i + j) % 2
                if (side and odd) or ((j == 0 or j == d) and not odd):
                    continue
                (x_checks if odd else z_checks).append((2 * i, 2 * j, 2 * i + j * width))
        x_order = ((1, 1), (-1, 1), (1, -1), (-1, -1))
        z_order = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    else:
        width = 2 * d - 1
        data = list(range(0, width * width, 2))
        for x in range(width):
            checks = x_checks if x % 2 else z_checks
            checks.extend((x, y, x + y * width) for y in range(1 - x % 2, width, 2))
        x_order = z_order = ((1, 0), (0, 1), (0, -1), (-1, 0))
    measure = sorted(x_checks + z_checks, key=lambda c: c[2])
    return x_checks, z_checks, measure, data, x_order, z_order


def _surface(distance, rounds, dimension, noise, rotated, basis):
    d = distance
    x_checks, z_checks, measure, data_qubits, x_order, z_order = _surface_layout(d, rotated)
    measure_qubits = [c[2] for c in measure]
    x_qubits = sorted(c[2] for c in x_checks)
    n, m = len(data_qubits), len(measure_qubits)
    width = 2 * d + 1 if rotated else 2 * d - 1
    # The data coordinates run from `low` to `high`, and the qubit at offset (dx, dy) from a
    # measure qubit is its index plus `offset(dx, dy)`.
    low, high = (1, 2 * d - 1) if rotated else (0, 2 * d - 2)

    def offset(dx, dy):
        if rotated:
            return dx - width if dy < 0 else dx
        return dx + dy * width

    # The exponents (see the module docstring), all 1 at q = 2.
    signed = dimension > 2

    def kappa(x, y):
        return -1 if signed and (x // 2 if rotated else x // 2 + y // 2) % 2 else 1

    def data_sign(x, y):
        return -1 if signed and ((x + y - 2) // 2 if rotated else x) % 2 else 1

    layers = []
    for k in range(4):
        controls, targets, negated_controls, negated_targets = [], [], [], []
        for checks, order, is_x in ((x_checks, x_order, True), (z_checks, z_order, False)):
            dx, dy = order[k]
            shift = offset(dx, dy)
            met = [c for c in checks if low <= c[0] + dx <= high and low <= c[1] + dy <= high]
            if signed:
                signs = [kappa(x, y) * (1 if is_x else data_sign(x + dx, y + dy)) for x, y, _ in met]
                for wanted, first, second in ((1, controls, targets), (-1, negated_controls, negated_targets)):
                    ancillas = [c[2] for c, sign in zip(met, signs) if sign == wanted]
                    partners = [a + shift for a in ancillas]
                    first.extend(ancillas if is_x else partners)
                    second.extend(partners if is_x else ancillas)
            else:
                ancillas = [c[2] for c in met]
                partners = [a + shift for a in ancillas]
                controls.extend(ancillas if is_x else partners)
                targets.extend(partners if is_x else ancillas)
        layers.append((controls, targets, negated_controls, negated_targets))

    b = _Builder(max(measure_qubits[-1], data_qubits[-1]) + 1, dimension, noise)

    def one_round():
        b.start_round(data_qubits)
        b.one("H", x_qubits)
        b.add("TICK")
        for layer in layers:
            b.two(*layer)
            b.add("TICK")
        b.one("H_INV", x_qubits)
        b.add("TICK")
        b.measure_reset(measure_qubits)

    b.reset(data_qubits, basis)
    b.reset(measure_qubits)
    one_round()
    chosen = x_checks if basis == "X" else z_checks
    measure_record = {q: i for i, q in enumerate(measure_qubits)}
    b.detectors([f"rec[-{m - measure_record[c[2]]}]" for c in chosen])

    def later_round():
        one_round()
        b.detectors(compare)

    if rounds > 1:
        compare = [f"rec[-{m - i}]-rec[-{2 * m - i}]" for i in range(m)]
        b.repeat(later_round, rounds - 1)
    b.measure(data_qubits, basis)

    def data_back(q):
        """The lookback of data qubit q in the final measurement."""
        return n - ((q // width) * d + q % width // 2 if rotated else q // 2)

    # A last detector is the check read off the data minus its ancilla's last record, as the later
    # minus the earlier record of a round. A Z check's ancilla reads the sum of exponent * z over the
    # data. An X check's reads minus the sum of exponent * M_X record, since M_X records k for the X
    # eigenvalue w^-k.
    is_x = basis == "X"
    final = []
    for x, y, q in chosen:
        terms = []
        for dx, dy in z_order:
            if low <= x + dx <= high and low <= y + dy <= high:
                back = data_back(q + offset(dx, dy))
                exponent = kappa(x, y) * (-1 if is_x else data_sign(x + dx, y + dy)) if signed else 1
                terms.append(f"-rec[-{back}]" if exponent < 0 else f"+rec[-{back}]")
        terms.append(f"-rec[-{n + m - measure_record[q]}]")
        text = "".join(terms)
        final.append(text[1:] if text[0] == "+" else text)
    b.detectors(final)

    # The logical operator of the memory's basis: a column (X) or row (Z) of data qubits, with the
    # exponents that commute with the checks of the other type.
    if basis == "X":
        line = [low + j * width for j in range(d)] if rotated else [2 * j * width for j in range(d)]
        flips = not rotated
    else:
        line = [low + 2 * i for i in range(d)] if rotated else [2 * i for i in range(d)]
        flips = True
    b.add("LOGICAL_OBSERVABLE",
          expr=_sum([(-1 if signed and flips and i % 2 else 1, data_back(q)) for i, q in enumerate(line)]))

    def info():
        def coords(c, t):
            return (float(c[0]), float(c[1]), float(t))

        detector_coords = [coords(c, 0) for c in chosen]
        detector_coords += [coords(c, t) for t in range(1, rounds) for c in measure]
        detector_coords += [coords(c, rounds) for c in chosen]
        if rotated:
            data = [(x, y) for y in range(1, 2 * d, 2) for x in range(1, 2 * d, 2)]
        else:
            data = [(q % width, q // width) for q in data_qubits]
        qubit_coords = {q: (float(x), float(y)) for q, (x, y) in zip(data_qubits, data)}
        qubit_coords.update((q, (float(x), float(y))) for x, y, q in measure)
        return dict(sorted(qubit_coords.items())), detector_coords

    return b.circuit, info


def _color(distance, rounds, dimension, noise):
    w = distance + (distance - 1) // 2
    # (2 * Stim's x, y) of each qubit, in index order.
    qubit, data, measure = {}, [], []
    for y in range(w):
        for x in range(w - y):
            c = (2 * x + y, y)
            qubit[c] = len(qubit)
            (measure if (x + 2 * y) % 3 == 2 else data).append(c)
    data_qubits = [qubit[c] for c in data]
    measure_qubits = [qubit[c] for c in measure]
    n, m = len(data), len(measure)
    data_record = {c: i for i, c in enumerate(data)}
    # Sublattice A is (x + 2 y) % 3 == 0 in triangular coordinates, x = (c[0] - c[1]) / 2.
    if dimension == 2:
        sublattices = [data_qubits]
    else:
        sublattices = [[qubit[c] for c in data if ((c[0] - c[1]) // 2 + 2 * c[1]) % 3 == k] for k in (0, 1)]
    layers = []
    for dx, dy in _COLOR_DELTAS:
        met = [c for c in sorted(measure) if (c[0] + dx, c[1] + dy) in data_record]
        layers.append(([qubit[x + dx, y + dy] for x, y in met], [qubit[c] for c in met]))

    b = _Builder(len(qubit), dimension, noise)

    def data_gate(noisy=True):
        for qubits, gates in zip(sublattices, _COLOR_GATES):
            for gate in gates:
                b.add(gate, qubits)
        if noisy:
            b.noise1(data_qubits, "d", b.clifford)

    def one_round():
        b.start_round(data_qubits)
        data_gate()
        b.add("TICK")
        for controls, targets in layers:
            b.two(controls, targets)
            b.add("TICK")
        b.measure_reset(measure_qubits)

    b.reset(list(range(len(qubit))))
    one_round()
    one_round()
    b.detectors([f"rec[-{m - i}]+rec[-{2 * m - i}]" for i in range(m)])
    compare = [f"rec[-{m - i}]+rec[-{2 * m - i}]+rec[-{3 * m - i}]" for i in range(m)]

    def later_round():
        one_round()
        b.detectors(compare)

    b.repeat(later_round, rounds - 2)

    # The data is read in the frame of the start: the basis change is part of the measurement, so it
    # comes after the flip noise and has no noise of its own.
    turns = -rounds % 3
    b.noise1(data_qubits, "p" if turns == 2 else "f", b.measure_flip)
    for _ in range(turns):
        data_gate(noisy=False)
    b.add("M", data_qubits)

    # The data records of each face, then those of the measure records whose sum the face's is.
    faces = []
    for i, (x, y) in enumerate(measure):
        face = "+".join([f"rec[-{n - data_record[x + dx, y + dy]}]" for dx, dy in _COLOR_DELTAS
                         if (x + dx, y + dy) in data_record])
        last, previous = n + m - i, n + 2 * m - i
        if rounds % 3 == 0:
            faces.append(f"{face}-rec[-{last}]")
        elif rounds % 3 == 1:
            faces.append(f"{face}-rec[-{previous}]")
        else:
            faces.append(f"{face}+rec[-{last}]+rec[-{previous}]")
    b.detectors(faces)
    b.add("LOGICAL_OBSERVABLE", expr=_sum([(1, n - data_record[c]) for c in data if c[1] == 0]))

    def info():
        def coords(c, *t):
            return (c[0] / 2, float(c[1]), *map(float, t))

        detector_coords = [coords(c, t) for t in range(rounds - 1) for c in measure]
        detector_coords += [coords(c, rounds - 1) for c in measure]
        return {i: coords(c) for c, i in qubit.items()}, detector_coords

    return b.circuit, info


def generated(code_task: str, *, distance: int, rounds: int, dimension: int = 2,
              after_clifford_depolarization: float = 0.0, before_round_data_depolarization: float = 0.0,
              before_measure_flip_probability: float = 0.0, after_reset_flip_probability: float = 0.0,
              return_info: bool = False):
    """
    The circuit of a memory experiment, as `stim.Circuit.generated` builds it, for qudits of prime
    dimension q.

    The module docstring gives the checks' signs, the colour code's gates and the noise at q > 2.

    Args:
        code_task (str): "repetition_code:memory", "surface_code:rotated_memory_z",
            "surface_code:rotated_memory_x", "surface_code:unrotated_memory_z",
            "surface_code:unrotated_memory_x" or "color_code:memory_xyz".
        distance (int): The code distance d, at least 2. The colour code needs an odd d >= 3.
        rounds (int): The number of rounds of check measurements, at least 1 (2 for the colour code).
        dimension (int): The qudit dimension q, a prime.
        after_clifford_depolarization (float): Depolarizing probability after each Clifford gate.
        before_round_data_depolarization (float): Depolarizing probability of each data qubit at the
            start of each round.
        before_measure_flip_probability (float): Probability of a flip before each measurement.
        after_reset_flip_probability (float): Probability of a flip after each reset.
        return_info (bool): Also return the coordinates and counts, as a `sdim.stim_io.StimInfo`,
            which `sdim.stim_io.to_stim` takes at q = 2. It writes out the coordinates of every round,
            which at d = 3 and a million rounds takes about 2.5 s and 1.4 GB.

    Returns:
        Circuit, or (Circuit, StimInfo) with `return_info`.

    Raises:
        ValueError: For an unknown code task, a distance or number of rounds that the code does not
            have, a dimension that is not a prime, a probability outside [0, 1], or a bool for any of
            these.
        TypeError: If distance, rounds or dimension is not an integer, or a probability is a list or
            an array.
    """
    if code_task not in _TASKS:
        raise ValueError(f"unknown code task {code_task!r}; the tasks are {', '.join(_TASKS)}")
    for name, value in (("distance", distance), ("rounds", rounds)):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer, not {value!r}")
    distance, rounds = operator.index(distance), operator.index(rounds)
    if isinstance(dimension, bool) or not _is_prime_dimension(operator.index(dimension)):
        raise ValueError(f"the qudit dimension q must be a prime, not {dimension!r}")
    dimension = operator.index(dimension)
    color = code_task == "color_code:memory_xyz"
    if color and (distance < 3 or distance % 2 == 0):
        raise ValueError(f"the colour code needs an odd distance of at least 3, not {distance}")
    if distance < 2:
        raise ValueError(f"the distance must be at least 2, not {distance}")
    least = 2 if color else 1
    if rounds < least:
        raise ValueError(f"{code_task} needs at least {least} rounds, not {rounds}")
    noise = (after_clifford_depolarization, before_round_data_depolarization,
             before_measure_flip_probability, after_reset_flip_probability)
    names = ("after_clifford_depolarization", "before_round_data_depolarization",
             "before_measure_flip_probability", "after_reset_flip_probability")
    for name, p in zip(names, noise):
        if isinstance(p, (list, tuple)) or getattr(p, "ndim", 0):
            raise TypeError(f"{name} must be one number, not a {type(p).__name__}")
        # NumPy's bool is not a bool subclass, and its dtype says what it is.
        if isinstance(p, bool) or getattr(getattr(p, "dtype", None), "kind", None) == "b":
            raise ValueError(f"{name} must be a probability, not {p!r}")
    if not all(0 <= p <= 1 for p in noise):
        raise ValueError(f"noise probabilities must be in [0, 1], not {noise}")
    noise = tuple(map(float, noise))

    if code_task == "repetition_code:memory":
        circuit, info = _repetition(distance, rounds, dimension, noise)
    elif color:
        circuit, info = _color(distance, rounds, dimension, noise)
    else:
        circuit, info = _surface(distance, rounds, dimension, noise, *_SURFACE_TASKS[code_task])
    if not return_info:
        return circuit

    from .stim_io import StimInfo
    qubit_coords, detector_coords = info()
    measurements = _measurement_count(code_task, distance, rounds)
    return circuit, StimInfo(num_qubits=circuit.num_qudits, qubit_coords=qubit_coords,
                             detector_coords=detector_coords, num_measurements=measurements,
                             num_detectors=len(detector_coords), num_observables=1)


def _measurement_count(code_task, distance, rounds):
    d = distance
    if code_task == "repetition_code:memory":
        return rounds * (d - 1) + d
    if code_task == "color_code:memory_xyz":
        w = d + (d - 1) // 2
        total = w * (w + 1) // 2
        measure = sum((x + 2 * y) % 3 == 2 for y in range(w) for x in range(w - y))
        return rounds * measure + total - measure
    rotated = _SURFACE_TASKS[code_task][0]
    data = d * d if rotated else d * d + (d - 1) * (d - 1)
    checks = d * d - 1 if rotated else 2 * d * (d - 1)
    return rounds * checks + data
