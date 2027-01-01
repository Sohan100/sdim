"""
Which faults in a circuit cause an error of its detector error model.

`sdim.dem.compile_unit_responses` gives, for each noise gate, what a unit X or Z fault on each of
its qudits adds to the detectors and observables.  A fault at that gate is a vector a of powers, and
it adds sum_j a_j * response_j mod q.  The faults that cause a given error therefore solve a linear
system with at most four unknowns, at any prime q.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from . import _backend
from ._observable_sums import repeat
from ._pauli import Pauli
from ._primes import isprime
from .circuit import Circuit
from ._gc import while_paused
from .dem import DetectorErrorModel, compile_unit_responses

__all__ = ["FaultLocation", "ExplainedError", "explain_errors"]


@dataclass(slots=True)
class FaultLocation:
    """
    The faults of one noise gate that cause an error.

    Attributes:
        instruction (int): Position of the N1 or N2 gate in `circuit.operations`.
        tick (int): The number of TICKs before it.
        source (str): The gate's name as `ErrorMechanism.source` gives it.
        qudits (tuple[int, ...]): The qudits of the gate.
        pauli (Pauli): One fault of the gate that causes the error.
        invisible (tuple[Pauli]): Faults that change no detector and no observable.  Every product of
            `pauli` with powers of these causes the same error.  Empty for a gate with a table.
        record (int, optional): The measurement record that the fault flips directly, when the next
            instruction on its qudit is that M or M_X.
        probability (float): The gate's probability.
        record_value (int, optional): What the fault adds to that record, mod q.
        qudit_coordinates (tuple): The coordinates of each of `qudits`, () where there are none.
    """

    instruction: int
    tick: int
    source: str
    qudits: tuple
    pauli: Pauli
    invisible: tuple = ()
    record: int | None = None
    probability: float = 0.0
    record_value: int | None = None
    qudit_coordinates: tuple = ()

    def __str__(self) -> str:
        text = f"tick {self.tick}, instruction {self.instruction}: {self.source} on {list(self.qudits)} applies {self.pauli}"
        if self.invisible:
            text += f" (times {', '.join(map(str, self.invisible))})"
        if any(self.qudit_coordinates):
            text += f" at {', '.join('(' + ', '.join(f'{c:g}' for c in xyz) + ')' for xyz in self.qudit_coordinates)}"
        if self.record is None:
            return text
        # A record flipped by 1 is just flipped, as at q = 2.
        return f"{text}, flipping rec[{self.record}]" + ("" if self.record_value == 1 else f" by {self.record_value}")


@dataclass(slots=True)
class ExplainedError:
    """
    An error and the faults that cause it.  `detector_coordinates` has those of the flipped detectors
    that have them, by detector number.
    """

    detectors: dict
    observables: dict
    locations: list
    detector_coordinates: dict = field(default_factory=dict)

    def __str__(self) -> str:
        flips = [f"D{d}+={v}" for d, v in sorted(self.detectors.items())]
        flips += [f"L{k}+={v}" for k, v in sorted(self.observables.items())]
        return "\n".join([" ".join(flips)] + [f"    {location}" for location in self.locations])


def _solve(columns: list, target: dict, q: int) -> tuple | None:
    """(one solution a of sum_j a_j columns[j] = target mod q, a basis of the null space), or None."""
    size = len(columns)
    rows = [[column.get(t, 0) for column in columns] + [target.get(t, 0)]
            for t in set(target).union(*columns)]
    pivots = []
    rank = 0
    for c in range(size):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][c]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inverse = pow(rows[rank][c], -1, q)
        rows[rank] = [v * inverse % q for v in rows[rank]]
        for i in range(len(rows)):
            factor = rows[i][c]
            if factor and i != rank:
                rows[i] = [(a - factor * b) % q for a, b in zip(rows[i], rows[rank])]
        pivots.append(c)
        rank += 1
    if any(row[size] for row in rows[rank:]):
        return None
    solution = [0] * size
    for i, c in enumerate(pivots):
        solution[c] = rows[i][size]
    basis = []
    for free in range(size):
        if free in pivots:
            continue
        vector = [0] * size
        vector[free] = 1
        for i, c in enumerate(pivots):
            vector[c] = -rows[i][free] % q
        basis.append(vector)
    return solution, basis


class _Gate:
    """A noise gate: its unit responses in the order X, Z on each of its qudits."""

    def __init__(self, instruction, tick, qudits):
        self.instruction, self.tick, self.qudits = instruction, tick, qudits
        self.source, self.probability = "", 0.0
        self.columns = [{} for _ in range(2 * len(qudits))]
        self.present = [False] * (2 * len(qudits))
        self.patterns: set | None = None      # supports of the listed class keys
        self.rows: list | None = None         # the Paulis of a table
        self.records = [None] * len(qudits)   # (record, basis) of the measurement right after
        self.effects: dict | None = None      # q = 2: {targets: [powers]}, made when first asked for


def _gates(circuit: Circuit, compiled) -> list:
    """One `_Gate` for each noise instruction, in circuit order."""
    gates, waiting = [], {}
    tick = record = 0
    n = circuit.num_qudits
    for position, op in enumerate(circuit.operations):
        name = op.name
        if name == "TICK":
            tick += 1
        elif name in ("N1", "N2"):
            qudits = (op.qudit_index % n,) if name == "N1" else (op.qudit_index % n, op.target_index % n)
            gate = _Gate(position, tick, qudits)
            gates.append(gate)
            table = (op.params or {}).get("pauli_probs")
            if table:
                if any("*" in key for key in table):
                    gate.patterns = {tuple(v != 0 for v in key) for key in table}
                else:
                    gate.rows = [list(key) for key in table]
            elif name == "N2" and (op.params or {}).get("prob_dist") is not None:
                q = int(circuit.dimension)
                gate.rows = [[i // q ** 3 % q, i // q ** 2 % q, i // q % q, i % q]
                             for i, p in enumerate(op.params["prob_dist"]) if p and i]
            for j, qudit in enumerate(qudits):
                waiting.setdefault(qudit, []).append((gate, j))
        elif op.qudit_index is not None and name not in ("I",):
            wires = [op.qudit_index % n] + ([] if op.target_index is None else [op.target_index % n])
            for wire in wires:
                for gate, j in waiting.pop(wire, ()):
                    if name in ("M", "M_X"):
                        gate.records[j] = (record, name)
            if name in ("M", "M_X"):
                record += 1
    # The responses come in circuit order; a gate with class keys has several entries.
    index, previous = -1, None
    for location in compiled.locations:
        if location.ir_index != previous:
            index, previous = index + 1, location.ir_index
        gate = gates[index]
        gate.probability += location.probability
        gate.source = location.source
        for coordinate, response in zip(_coordinates(location), location.responses):
            gate.columns[coordinate] = response
            gate.present[coordinate] = True
    if index != len(gates) - 1:
        raise RuntimeError("the noise gates of the circuit and of its responses differ")
    return gates


def _coordinates(location) -> list:
    """Which of X, Z on each qudit the responses of a location stand for."""
    channel = location.channel
    if channel == "f":
        return [0]
    if channel == "p":
        return [1]
    if "*" in channel:                        # a class key such as "X*" or "Z*,X*Z*"
        words = channel.split(",")
        return [2 * k + j for k, word in enumerate(words) for j, letter in enumerate("XZ") if letter + "*" in word]
    return list(range(2 * len(location.qudits)))


def _faults(gate: _Gate, target: dict, q: int):
    """(powers, null basis) for the faults of `gate` that add `target`."""
    if gate.rows is not None:
        # A table lists its Paulis; one that adds a nonzero multiple of the target counts.
        for row in gate.rows:
            total: dict = {}
            for a, column in zip(row, gate.columns):
                if a:
                    for t, v in column.items():
                        total[t] = (total.get(t, 0) + a * v) % q
            total = {t: v for t, v in total.items() if v}
            if total.keys() == target.keys() and total:
                first = next(iter(target))
                scale = total[first] * pow(target[first], -1, q) % q
                if all(total[t] == scale * target[t] % q for t in target):
                    yield row, []
        return
    columns = [j for j, present in enumerate(gate.present) if present]
    solved = _solve([gate.columns[j] for j in columns], target, q)
    if solved is None:
        return
    solution, basis = solved

    def full(vector):
        out = [0] * len(gate.present)
        for j, a in zip(columns, vector):
            out[j] = a
        return out

    if gate.patterns is not None:
        # Only the listed classes: add null vectors until the support is one of them.
        choices = [solution]
        for vector in basis:
            choices = [[(a + k * b) % q for a, b in zip(choice, vector)] for choice in choices for k in (0, 1)]
        found = next((c for c in choices if tuple(a != 0 for a in full(c)) in gate.patterns), None)
        if found is not None:
            yield full(found), []
        return
    yield full(solution), [full(vector) for vector in basis]


def _faults_of_bits(gate: _Gate, target: frozenset):
    """`_faults` at q = 2, where a gate has at most 16 faults: all their effects at once."""
    if gate.effects is None:
        sums = [(frozenset(), [0] * len(gate.present))]
        for j, present in enumerate(gate.present):
            if present:
                column = frozenset(gate.columns[j])
                sums += [(effect ^ column, powers[:j] + [1] + powers[j + 1:]) for effect, powers in sums]
        nulls = [powers for effect, powers in sums[1:] if not effect]
        # A basis of the faults that change nothing, and one fault for each effect.
        basis: list = []
        span = {(0,) * len(gate.present)}
        for powers in nulls:
            if tuple(powers) not in span:
                basis.append(powers)
                span |= {tuple((a + b) & 1 for a, b in zip(powers, other)) for other in span}
        gate.effects = {}
        for effect, powers in sums:
            gate.effects.setdefault(effect, [(powers, basis)])
    return gate.effects.get(target, ())


def _pauli(gate: _Gate, powers: list, q: int) -> Pauli:
    """The Pauli of `powers`, which are already reduced mod q.  There are many, so no checks."""
    if len(gate.qudits) == 1:
        factors = {gate.qudits[0]: (powers[0], powers[1])} if powers[0] or powers[1] else {}
    else:
        first, second = gate.qudits
        if first < second:
            pairs = ((first, powers[0], powers[1]), (second, powers[2], powers[3]))
        else:
            pairs = ((second, powers[2], powers[3]), (first, powers[0], powers[1]))
        factors = {qudit: (x, z) for qudit, x, z in pairs if x or z}
    pauli = object.__new__(Pauli)
    pauli.dimension, pauli.phase, pauli.factors = q, 0, factors
    return pauli


def _targets_of(errors, num_detectors: int) -> list:
    """{target: value} of each error to explain."""
    if isinstance(errors, DetectorErrorModel):
        return [dict(generator) for mechanism in errors.mechanisms for generator in mechanism.generators if generator]
    out = []
    for error in errors:
        target = dict(error.detectors)
        target.update({num_detectors + k: v for k, v in error.observables.items()})
        out.append(target)
    return out


def explain_errors(circuit: Circuit, errors=None, *, one_location: bool = False, info=None) -> Sequence:
    """
    The faults of `circuit` that cause each error.

    Args:
        circuit (Circuit): A noisy Clifford circuit of prime dimension with detectors.
        errors (optional): What to explain: the `ErrorSet` of a shortest error search, any objects
            with `detectors` and `observables` dicts, or a DetectorErrorModel (each generator of
            each mechanism).  By default the circuit's own model, each distinct effect once.
        one_location (bool): Keep only the first location of each error.
        info (StimInfo, optional): The coordinates of qudits and detectors, as `from_stim` with
            `return_info=True` gives them.

    Returns:
        Sequence[ExplainedError]: One per error, in order.  The extension makes the objects of an error
            when it is first read.  A location causes the error when some fault of the gate adds
            exactly its values; for a gate with a table, a nonzero multiple also counts.  An error
            that no single gate causes has no locations.
    """
    q = int(circuit.dimension)
    if not isprime(q):
        raise ValueError(f"explaining errors needs a prime dimension, not {q}")
    if errors is not None and not isinstance(errors, DetectorErrorModel):
        errors = list(errors)
    return while_paused(_explain_either, circuit, q, errors, one_location, info)


def _explain_either(circuit: Circuit, q: int, errors, one_location: bool, info) -> Sequence:
    """`explain_errors` with the extension, or in Python where that does not take the circuit."""
    # The object has each line of an observable of joined circuits as one of its own.
    if _backend._native() is not None and not repeat([circuit]):
        from ._error_index import explain

        found = explain(circuit, errors, bool(one_location), info)
        if found is not None:
            return found
    return _explain(circuit, q, errors, one_location, info)


def _location(gate: _Gate, powers: list, basis: list, q: int, at_qudit, paulis: dict) -> FaultLocation:
    """The fault of `powers`; the Paulis of one gate are made once (`paulis`)."""
    record = value = None
    for k in range(len(gate.qudits)):
        after = gate.records[k]
        if after is not None and powers[2 * k + (after[1] == "M_X")]:
            record, value = after[0], powers[2 * k + (after[1] == "M_X")] % q
    made = []
    for vector in (powers, *basis):
        key = tuple(vector)
        pauli = paulis.get(key)
        if pauli is None:
            pauli = paulis[key] = _pauli(gate, vector, q)
        made.append(pauli)
    return FaultLocation(gate.instruction, gate.tick, gate.source, gate.qudits, made[0], tuple(made[1:]), record,
                         gate.probability, value, tuple(tuple(at_qudit.get(a, ())) for a in gate.qudits))


def _explain(circuit: Circuit, q: int, errors, one_location: bool, info) -> list:
    compiled = compile_unit_responses(circuit)
    num_detectors = compiled.num_detectors
    default = errors is None
    if default:
        errors = DetectorErrorModel.from_circuit(circuit)
    targets = [{t: v % q for t, v in target.items() if v % q} for target in _targets_of(errors, num_detectors)]
    if default:
        targets = list({frozenset(target.items()): target for target in targets}.values())
    gates = _gates(circuit, compiled)
    at_qudit = info.qubit_coords if info is not None else {}
    at_detector = info.detector_coords if info is not None else []
    locations: list = [[] for _ in targets]
    if q == 2 and all(gate.rows is None and gate.patterns is None for gate in gates):
        # One pass over the gates: each effect of a gate is looked up among the errors asked for.
        wanted: dict = {}
        for index, target in enumerate(targets):
            wanted.setdefault(frozenset(target), []).append(index)
        wanted.pop(frozenset(), None)
        for gate in gates:
            _faults_of_bits(gate, frozenset())         # makes gate.effects
            paulis: dict = {}
            for effect, faults in gate.effects.items():
                for index in wanted.get(effect, ()):
                    if not (one_location and locations[index]):
                        locations[index].append(_location(gate, *faults[0], q, at_qudit, paulis))
    else:
        # The gates that reach each target, so that each error looks only at those that reach all of its.
        reach: dict = {}
        for index, gate in enumerate(gates):
            for t in set().union(*gate.columns):
                reach.setdefault(t, set()).add(index)
        nothing: set = set()
        made: list = [{} for _ in gates]
        for found, target in zip(locations, targets):
            sets = sorted((reach.get(t, nothing) for t in target), key=len)
            for index in sorted(sets[0].intersection(*sets[1:])) if sets else ():
                for powers, basis in _faults(gates[index], target, q):
                    found.append(_location(gates[index], powers, basis, q, at_qudit, made[index]))
                    if one_location:
                        break
                if one_location and found:
                    break
    return [ExplainedError({t: v for t, v in target.items() if t < num_detectors},
                           {t - num_detectors: v for t, v in target.items() if t >= num_detectors}, found,
                           {t: tuple(at_detector[t]) for t in sorted(target)
                            if t < len(at_detector) and at_detector[t]} if at_detector else {})
            for target, found in zip(targets, locations)]
