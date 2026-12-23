"""
The shortest and the likeliest undetectable logical error of a model as a weighted MaxSAT problem.

The variables of a mechanism say which of its effects is applied.  Each detector and observable has
a running sum mod q over the mechanisms that reach it, one variable per residue and exactly one of
them true.  Hard clauses make every detector end at 0 and some observable end elsewhere; a soft
clause for each mechanism asks for it to stay unused.  The output is in the WDIMACS format, and
comment lines name the variables of each mechanism.
"""

from __future__ import annotations

import math

from .dem import DetectorErrorModel

__all__ = ["shortest_error_sat_problem", "likeliest_error_sat_problem"]


class _Problem:
    def __init__(self):
        self.variables = 0
        self.hard: list = []
        self.soft: list = []        # (weight, clause)
        self.comments: list = []

    def new(self, count: int = 1) -> list:
        first = self.variables + 1
        self.variables += count
        return list(range(first, first + count))

    def at_most_one(self, literals: list) -> None:
        for i, a in enumerate(literals):
            self.hard += [(-a, -b) for b in literals[i + 1:]]

    def text(self, more: list = ()) -> str:
        """The WDIMACS file; `more` holds finished hard clauses, one or several to an entry."""
        top = 1 + sum(weight for weight, _ in self.soft)
        lines = [f"c {comment}" for comment in self.comments]
        count = len(self.hard) + len(self.soft) + sum(entry.count("\n") + 1 for entry in more)
        lines.append(f"p wcnf {self.variables} {count} {top}")
        lines += [f"{weight} {' '.join(map(str, clause))} 0" for weight, clause in self.soft]
        lines += [f"{top} {' '.join(map(str, clause))} 0" for clause in self.hard]
        lines += more
        return "\n".join(lines) + "\n"


def _as_model(model) -> DetectorErrorModel:
    return model if isinstance(model, DetectorErrorModel) else DetectorErrorModel.from_circuit(model)


def _encode(model: DetectorErrorModel, weight_of) -> str:
    """
    The problem of `model`.  `weight_of(mechanism, row)` is the weight of using it (`row` of a
    table, else None), or None to leave it out.
    """
    q = int(model.dimension)
    # Every mechanism takes about q^2 clauses for each target it reaches.
    size = q * q * sum(len(g) for mechanism in model.mechanisms for g in mechanism.generators)
    if size > 50_000_000:
        raise ValueError(f"the problem would have about {size:.1e} clauses: it grows as q^2, and q is {q}")
    problem = _Problem()
    # Per target, the choices that add to it: (variables, values), one of which may be true.
    terms: dict = {}
    for index, mechanism in enumerate(model.mechanisms):
        table = mechanism.table
        if table is None:
            weight = weight_of(mechanism, None)
            generators = [g for g in mechanism.generators if g]
            if weight is None or not generators:
                continue
            used = None
            if len(generators) > 1:
                (used,) = problem.new()
                problem.soft.append((weight, (-used,)))
            names = []
            for generator in generators:
                choice = problem.new(q - 1)         # the multiple 1 .. q - 1; none means 0
                problem.at_most_one(choice)
                names.append(f"{choice[0]}..{choice[-1]}")
                if used is None:
                    problem.soft += [(weight, (-v,)) for v in choice]
                else:
                    problem.hard += [(-v, used) for v in choice]
                for target, value in generator.items():
                    terms.setdefault(target, []).append((choice, [a * value % q for a in range(1, q)]))
            problem.comments.append(f"mechanism {index}: multiples of generators at {' '.join(names)}")
        else:
            rows, effects, weights = [], [], []
            for row, coefficients in enumerate(table.coefficients.tolist()):
                effect: dict = {}
                for a, generator in zip(coefficients, mechanism.generators):
                    for target, value in generator.items():
                        effect[target] = (effect.get(target, 0) + a * value) % q
                effect = {t: v for t, v in effect.items() if v}
                weight = weight_of(mechanism, row)
                if effect and weight is not None:
                    rows.append(row)
                    effects.append(effect)
                    weights.append(weight)
            if not rows:
                continue
            choice = problem.new(len(rows))
            problem.at_most_one(choice)
            problem.soft += [(weight, (-v,)) for weight, v in zip(weights, choice)]
            for target in sorted(set().union(*effects)):
                terms.setdefault(target, []).append((choice, [effect.get(target, 0) for effect in effects]))
            problem.comments.append(f"mechanism {index}: table rows {rows} at {choice[0]}..{choice[-1]}")

    top = 1 + sum(weight for weight, _ in problem.soft)
    flipped = []
    chains = _chains_of_bits(problem, terms, top, model.num_detectors, flipped) if q == 2 else []
    for target in () if q == 2 else sorted(terms):
        state = None            # variables of the running sum, None while it is 0
        for choice, values in terms[target]:
            following = problem.new(q)
            problem.at_most_one(following)
            for total in range(q) if state is not None else (0,):
                before = () if state is None else (-state[total],)
                for variable, value in zip(choice, values):
                    problem.hard.append((*before, -variable, following[(total + value) % q]))
                # None of the choice is true.
                problem.hard.append((*before, *choice, following[total]))
            state = following
        if target < model.num_detectors:
            problem.hard.append((state[0],))
        else:
            flipped.append(-state[0])
    if flipped:
        problem.hard.append(tuple(flipped))
    else:
        # No mechanism reaches an observable: say so with two clauses that cannot both hold.
        (never,) = problem.new()
        problem.hard += [(never,), (-never,)]
    return problem.text(chains)


def _chains_of_bits(problem: _Problem, terms: dict, top: int, num_detectors: int, flipped: list) -> list:
    """The running sums at q = 2 as finished lines: one variable for each value, four clauses a term."""
    lines: list = []
    variable = problem.variables
    for target in sorted(terms):
        state = 0               # the variable of "the sum is 0"; the next one is "the sum is 1"
        for (v,), values in terms[target]:
            a, b = variable + 1, variable + 2
            variable = b
            flips = values[0]
            lines.append(f"{top} {-a} {-b} 0")
            if not state:
                lines.append(f"{top} {-v} {b if flips else a} 0\n{top} {v} {a} 0")
            else:
                one = state + 1
                on_zero, on_one = (b, a) if flips else (a, b)
                lines.append(f"{top} {-state} {-v} {on_zero} 0\n{top} {-state} {v} {a} 0\n"
                             f"{top} {-one} {-v} {on_one} 0\n{top} {-one} {v} {b} 0")
            state = a
        if target < num_detectors:
            lines.append(f"{top} {state} 0")
        else:
            flipped.append(-state)
    problem.variables = variable
    return lines


def _check_format(format: str) -> None:
    if format != "WDIMACS":
        raise ValueError(f"the format is 'WDIMACS', not {format!r}")


def shortest_error_sat_problem(model, *, format: str = "WDIMACS") -> str:
    """
    The fault distance as a MaxSAT problem: its optimal cost is the number of errors in the
    smallest undetectable logical error, as `shortest_error` counts them.

    Args:
        model (DetectorErrorModel or Circuit): A circuit is turned into its model first.
        format (str): "WDIMACS".

    Returns:
        str: The problem.  Without any logical error it has no solution.
    """
    _check_format(format)

    def weight(mechanism, row):
        return 1 if mechanism.probability > 0 else None

    return _encode(_as_model(model), weight)


def likeliest_error_sat_problem(model, *, quantization: int = 100, format: str = "WDIMACS") -> str:
    """
    The most probable undetectable logical error as a MaxSAT problem.

    Each effect weighs its log odds against doing nothing, scaled so the largest is `quantization`
    and rounded, as `stim.Circuit.likeliest_error_sat_problem` does.  The effects of one mechanism
    exclude each other here, while Stim splits a depolarizing error into independent ones, so at
    q = 2 the two can have different weights and optima for circuits with depolarizing noise.

    Args:
        model (DetectorErrorModel or Circuit): A circuit is turned into its model first.
        quantization (int): The largest weight.
        format (str): "WDIMACS".

    Returns:
        str: The problem.
    """
    _check_format(format)
    if quantization < 1:
        raise ValueError("quantization must be at least 1")
    model = _as_model(model)
    q = int(model.dimension)

    def log_odds(mechanism, row):
        p = mechanism.probability
        if row is None:
            rank = sum(1 for g in mechanism.generators if g)
            if p <= 0 or not rank:
                return None
            # Each of the q^rank values of the coefficients, 0 among them, has probability p / q^rank.
            each = p / q ** rank
            none = 1 - p + each
        else:
            each = float(mechanism.table.probabilities[row])
            none = 1 - p
        if each <= 0:
            return None
        if each > none:
            raise ValueError("an error that is more likely than no error has no MaxSAT weight here")
        return math.log(none / each) if none > 0 else 0.0

    odds = [log_odds(m, row) for m in model.mechanisms
            for row in ([None] if m.table is None else range(len(m.table.probabilities)))]
    largest = max((value for value in odds if value is not None), default=0.0)

    def weight(mechanism, row):
        value = log_odds(mechanism, row)
        return None if value is None else round(quantization * value / largest) if largest else 0

    return _encode(model, weight)
