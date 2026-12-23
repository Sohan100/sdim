"""
Random circuits with loops, and a comparison of a function on the folded and the written-out form of
each.  Test support, not part of the sdim package.

`random_case(seed, q)` gives a LoopCase.  Its program is a tree of steps and loops, from which it
makes three circuits:

    case.flat()     every round written out with add_gate
    case.folded()   the loops kept in the circuit's arrays, detectors as sums of records
    case.text()     Stim circuit text with REPEAT blocks (None with noise that the text cannot say)

Every detector and observable of a case is free of measurement randomness in every round, so the
case has a detector error model.  The generator gets this from its own symbolic run of the written-out
program: a qudit of the first register holds a linear form in the outcomes of the random
measurements, and a detector is a short sum of records whose forms cancel in every round.

`disagreements(folded_function, flat_function, ...)` runs both on many cases and returns the seeds
where they differ.
"""
from __future__ import annotations

import random

import numpy as np

from sdim import Circuit
from sdim.circuit import operations_of

_WINDOW = 14        # how far back a detector or observable looks


class _Loop:
    def __init__(self, count, body):
        self.count, self.body = count, body


class _Step:
    """
    One entry of the program.  kind is "gate" (name, qudits, params), "measure" (name, qudit),
    "feedback" (qudit, pauli, lookback), "detector" (slot) or "observable" (slot, index).
    """

    def __init__(self, kind, name=None, qudits=(), params=None, lookback=0, index=0):
        self.kind, self.name, self.qudits = kind, name, tuple(qudits)
        self.params = params or {}
        self.lookback, self.index = lookback, index
        self.terms = []             # detector and observable: [(lookback, coefficient)]


def _unrolled(program):
    for node in program:
        if isinstance(node, _Loop):
            for _ in range(node.count):
                yield from _unrolled(node.body)
        else:
            yield node


def _steps(program):
    """Every step once."""
    for node in program:
        if isinstance(node, _Loop):
            yield from _steps(node.body)
        else:
            yield node


class LoopCase:
    def __init__(self, seed, q, num_qudits, program, observables, text_ok):
        self.seed, self.q, self.num_qudits = seed, q, num_qudits
        self.program, self.observables, self.text_ok = program, observables, text_ok

    def __repr__(self):
        return f"random_case({self.seed}, q={self.q})"

    def records(self):
        """The number of measurement records of the written-out circuit."""
        return sum(step.kind == "measure" for step in _unrolled(self.program))

    def _observable_sums(self):
        """For each observable, {absolute record: coefficient} over all the rounds."""
        sums = [{} for _ in range(self.observables)]
        records = 0
        for step in _unrolled(self.program):
            if step.kind == "measure":
                records += 1
            elif step.kind == "observable":
                for lookback, coef in step.terms:
                    at = records + lookback
                    sums[step.index][at] = (sums[step.index].get(at, 0) + coef) % self.q
        return sums

    def flat(self) -> Circuit:
        circuit = Circuit(self.num_qudits, self.q)
        records = 0
        for step in _unrolled(self.program):
            if step.kind == "gate":
                circuit.add_gate(step.name, *step.qudits, **step.params)
            elif step.kind == "measure":
                circuit.add_gate(step.name, step.qudits[0])
                records += 1
            elif step.kind == "feedback":
                circuit.add_gate("FEEDBACK", step.qudits[0], rec=step.lookback, pauli=step.name)
            elif step.kind == "detector":
                circuit.add_gate("DETECTOR", expr=_expression(
                    {lookback: coef for lookback, coef in step.terms}, self.q))
        for sums in self._observable_sums():
            circuit.add_gate("LOGICAL_OBSERVABLE",
                             expr=_expression({at - records: coef for at, coef in sums.items()}, self.q))
        return circuit

    def folded(self) -> Circuit:
        """The circuit with its loops in the store, made with the store's private calls."""
        circuit = Circuit(self.num_qudits, self.q)
        store = operations_of(circuit)
        data = circuit.gate_data

        def head(name, keys, fixed):
            gate = data.get_gate_id(name)
            return data, gate, data.get_gate_name(gate), name, keys, fixed

        def walk(nodes, records):
            for step in nodes:
                if isinstance(step, _Loop):
                    store._open_loop(step.count)
                    per_round = walk(step.body, records) - records
                    store._close_loop()
                    records += per_round * step.count
                elif step.kind == "gate":
                    circuit.add_gate(step.name, *step.qudits, **step.params)
                elif step.kind == "measure":
                    circuit.add_gate(step.name, step.qudits[0])
                    records += 1
                elif step.kind == "feedback":
                    store._append_terms(head("FEEDBACK", ("rec", "pauli"), (None, step.name)), [step.qudits[0]],
                                        [step.lookback], [1], self.q, records)
                elif step.kind == "detector":
                    store._append_terms(head("DETECTOR", ("expr",), (None,)), None,
                                        [k for k, _ in step.terms], [c for _, c in step.terms], self.q, records)
            return records

        records = walk(self.program, 0)
        for sums in self._observable_sums():
            store._append_terms(head("LOGICAL_OBSERVABLE", ("expr",), (None,)), None,
                                [at - records for at in sums], list(sums.values()), self.q, records)
        return circuit

    def text(self) -> str | None:
        if not self.text_ok:
            return None
        lines = []

        def records_of(terms):
            # The text has no coefficients: a record listed c times has coefficient c.
            return " ".join(f"rec[{k}]" for k, c in terms for _ in range(c))

        def walk(nodes, indent):
            for step in nodes:
                pad = "    " * indent
                if isinstance(step, _Loop):
                    lines.append(f"{pad}REPEAT {step.count} {{")
                    walk(step.body, indent + 1)
                    lines.append(pad + "}")
                elif step.kind in ("gate", "measure"):
                    lines.extend(pad + line for line in _text_of(step))
                elif step.kind == "feedback":
                    lines.append(f"{pad}C{step.name} rec[{step.lookback}] {step.qudits[0]}")
                elif step.kind == "detector":
                    lines.append(f"{pad}DETECTOR {records_of(step.terms)}")
                else:
                    lines.append(f"{pad}OBSERVABLE_INCLUDE({step.index}) {records_of(step.terms)}")

        walk(self.program, 0)
        for index in range(self.observables):
            lines.append(f"OBSERVABLE_INCLUDE({index})")
        return "\n".join(lines) + "\n"


def _expression(terms: dict, q: int) -> str:
    parts = [f"rec[{k}]" if c % q == 1 else f"{c % q}*rec[{k}]" for k, c in sorted(terms.items()) if c % q]
    return " + ".join(parts) or "0"


_TEXT_NAMES = {"H": "H", "P": "S", "CNOT": "CX", "CZ": "CZ", "SWAP": "SWAP", "X": "X", "Z": "Z", "TICK": "TICK",
               "M": "M", "M_X": "MX", "RESET": "R"}


def _text_of(step):
    where = " ".join(str(a) for a in step.qudits)
    params = step.params
    if step.name == "N1":
        name = {"d": "DEPOLARIZE1", "f": "X_ERROR", "p": "Z_ERROR"}[params.get("noise_channel", "d")]
        return [f"{name}({params['prob']!r}) {where}"]
    if step.name == "N2":
        return [f"DEPOLARIZE2({params['prob']!r}) {where}"]
    return [f"{_TEXT_NAMES[step.name]} {where}".strip()]


def random_case(seed: int, q: int = 2, *, noise: str = "text", feedback: bool = False) -> LoopCase:
    """
    A random program with loops.

    Args:
        seed (int): The same seed, q and noise give the same case.
        q (int): The qudit dimension, a prime.
        noise (str): "none", "text" (depolarizing, flip and phase noise, which the text can say)
            or "all" (also pauli_probs tables and N2 prob_dist arrays; such cases have no text).
        feedback (bool): Add Pauli feedback on measurement records.  sdim.dem and the frame sampler
            refuse it, so it is off unless the function under test runs it.
    """
    rng = random.Random(f"{seed},{q},{noise},{feedback}")
    z_count, x_count = rng.randint(2, 4), rng.randint(1, 2)
    z = list(range(z_count))                        # the register that is read in the Z basis
    x = list(range(z_count, z_count + x_count))     # the register that is read in the X basis
    n = z_count + x_count
    observables = rng.randint(0, 2)
    text_ok = True

    def probability(largest):
        return rng.choice([0.0, 0.001, 0.01, 0.1, rng.random() * largest])

    def noise_step():
        nonlocal text_ok
        a, b = rng.sample(range(n), 2)
        kind = rng.randrange(6 if noise == "all" else 3)
        if kind == 0:
            channel = rng.choice("dfp")
            return _Step("gate", "N1", [a], {"prob": probability(0.3), "noise_channel": channel})
        if kind in (1, 2):
            return _Step("gate", "N2", [a, b], {"prob": probability(0.3)})
        text_ok = False
        if kind == 3:
            table = {key: rng.random() / 8 for key in rng.sample(["X", "XZ", "Z"], rng.randint(1, 3))}
            return _Step("gate", "N1", [a], {"pauli_probs": table})
        if kind == 4 or q > 5:
            words = ("I", "X", "XZ", "Z")
            keys = rng.sample([f"{u},{v}" for u in words for v in words][1:], rng.randint(1, 4))
            return _Step("gate", "N2", [a, b], {"pauli_probs": {key: rng.random() / 16 for key in keys}})
        dist = np.zeros(q ** 4)
        dist[rng.sample(range(1, q ** 4), 3)] = 0.01
        dist[0] = 1 - dist.sum()
        return _Step("gate", "N2", [a, b], {"prob_dist": dist})

    def block(depth, records, budget):
        """(nodes, records after them).  `records` is the number before, in every round."""
        nodes = []
        for _ in range(rng.randint(2, 8)):
            pick = rng.random()
            a, b = rng.sample(z, 2)
            if pick < 0.16 and depth < 3 and budget > 1:
                count = rng.choice([1, 2, 2, 3, 4, rng.randint(1, min(budget, 12))])
                body, after = block(depth + 1, records, max(1, budget // count))
                nodes.append(_Loop(count, body))
                records += count * (after - records)
            elif pick < 0.34:
                nodes.append(rng.choice([
                    _Step("gate", "CNOT", [a, b]), _Step("gate", "CZ", [a, b]), _Step("gate", "SWAP", [a, b]),
                    _Step("gate", "X", [a]), _Step("gate", "Z", [rng.randrange(n)]), _Step("gate", "P", [a]),
                    _Step("gate", "TICK"), _Step("gate", "SWAP", rng.sample(x, 2) if len(x) > 1 else [a, b])]))
            elif pick < 0.50 and noise != "none":
                nodes.append(noise_step())
            elif pick < 0.60:
                nodes.append(_Step("measure", "M", [a]))
                records += 1
                if rng.random() < 0.4:
                    nodes.append(_Step("gate", "RESET", [a]))
            elif pick < 0.66:
                # A measurement of the X register, then its preparation for the next one.
                c = rng.choice(x)
                nodes.append(_Step("measure", "M_X", [c]))
                records += 1
            elif pick < 0.70:
                c = rng.choice(x)
                nodes += [_Step("gate", "RESET", [c]), _Step("gate", "H", [c])]
            elif pick < 0.76:
                # A coin: a measurement with a random result.
                nodes += [_Step("gate", "RESET", [a]), _Step("gate", "H", [a]), _Step("measure", "M", [a])]
                records += 1
            elif pick < 0.79:
                # Noise between a basis change and its inverse (H has order 4).
                nodes.append(_Step("gate", "H", [a]))
                if noise != "none":
                    nodes.append(_Step("gate", "N1", [a], {"prob": probability(0.3), "noise_channel": "p"}))
                nodes += [_Step("gate", "H", [a]) for _ in range(3)]
            elif pick < 0.84 and records and feedback:
                nodes.append(_Step("feedback", "X" if rng.random() < 0.7 else "Z", [a],
                                   lookback=-rng.randint(1, min(records, _WINDOW))))
            elif pick < 0.97 and records:
                nodes.append(_Step("detector"))
            elif observables and records:
                nodes.append(_Step("observable", index=rng.randrange(observables)))
        return nodes, records

    program = [_Step("gate", "RESET", [a]) for a in range(n)] + [_Step("gate", "H", [c]) for c in x]
    records = 0
    for _ in range(rng.randint(0, 4)):              # records for the first round to look back to
        program.append(_Step("measure", "M", [rng.choice(z)]))
        records += 1
    for _ in range(rng.choice([1, 1, 2, 3])):
        nodes, records = block(0, records, 12)
        if rng.random() < 0.6:
            count = rng.choice([1, 2, 3, 5, 8, 20])
            body, after = block(1, records, max(1, 12 // count))
            nodes.append(_Loop(count, body))
            records += count * (after - records)
        program += nodes
    case = LoopCase(seed, q, n, program, observables, text_ok)
    _choose_sums(case, x, rng)
    return case


def _choose_sums(case, x, rng):
    """Gives each detector and observable records whose randomness cancels in every round."""
    q = case.q
    value = [{} for _ in range(case.num_qudits)]    # qudit -> {coin: coefficient}
    records = []                                    # the form of each record
    seen = {}                                       # step -> the forms before it, one list per round
    coins = 0
    steps = list(_unrolled(case.program))

    def add(u, v, c):
        out = dict(u)
        for coin, k in v.items():
            out[coin] = (out.get(coin, 0) + c * k) % q
            if not out[coin]:
                del out[coin]
        return out

    for at, step in enumerate(steps):
        if step.kind == "gate":
            if step.name == "RESET":
                value[step.qudits[0]] = {}
                after = steps[at + 1] if at + 1 < len(steps) else None
                if (step.qudits[0] not in x and after is not None and after.name == "H"
                        and after.qudits == step.qudits):
                    value[step.qudits[0]] = {coins: 1}      # the coin that the M after H reads
                    coins += 1
            elif step.name == "CNOT":
                value[step.qudits[1]] = add(value[step.qudits[1]], value[step.qudits[0]], 1)
            elif step.name == "SWAP":
                a, b = step.qudits
                value[a], value[b] = value[b], value[a]
        elif step.kind == "measure":
            # The X register starts in |+> and only has phase errors and swaps: M_X reads a constant.
            records.append({} if step.name == "M_X" else value[step.qudits[0]])
        elif step.kind == "feedback":
            if step.name == "X":
                value[step.qudits[0]] = add(value[step.qudits[0]], records[step.lookback], 1)
        elif step.kind in ("detector", "observable"):
            seen.setdefault(step, []).append(records[-_WINDOW:])

    for step, rounds in seen.items():
        reach = min(len(window) for window in rounds)

        def cancels(terms):
            for window in rounds:
                total = {}
                for lookback, coef in terms:
                    total = add(total, window[lookback], coef)
                if total:
                    return False
            return True

        choices = [[(-i, 1)] for i in range(1, reach + 1)]
        choices += [[(-i, 1), (-j, c)] for i in range(1, reach + 1) for j in range(i + 1, reach + 1)
                    for c in sorted({1, q - 1})]
        rng.shuffle(choices)
        if step.kind == "detector" and rng.random() < 0.7:
            choices.sort(key=lambda terms: -len(terms))     # sums of two records first
        step.terms = next((terms for terms in choices if cancels(terms)), [])


# -- the comparison ---------------------------------------------------------------------------

def model_lines(model) -> dict:
    """
    The error lines of a DetectorErrorModel's text as {(targets): [probabilities]}, without the
    comments, which name rows, and without regard to their order.
    """
    head, lines = [], {}
    for line in str(model).splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("ERROR("):
            probability, targets = line[6:].split(")", 1)
            lines.setdefault(targets.strip(), []).append(float(probability))
        elif line:
            head.append(line)
    return {"head": head, **{targets: sorted(found) for targets, found in lines.items()}}


def same_model(a, b, tolerance: float = 1e-12) -> bool:
    """Whether two error models have the same lines, probabilities equal to the tolerance."""
    a, b = model_lines(a), model_lines(b)
    if a.keys() != b.keys() or a.pop("head") != b.pop("head"):
        return False
    return all(len(a[k]) == len(b[k]) and np.allclose(a[k], b[k], rtol=0, atol=tolerance) for k in a)

def disagreements(folded_function, flat_function, *, seeds, dimensions=(2, 3, 5), noise="text", same=None,
                  form="folded", feedback=False, stop_after=5) -> list:
    """
    Runs folded_function on the folded circuit (form="folded") or on (REPEAT text, q) (form="text") of
    each case and flat_function on the written-out circuit, and lists (case, what differed) where they
    differ.

    Args:
        folded_function, flat_function (callable): flat_function takes a circuit, folded_function a
            circuit, or a text and q.
        seeds (iterable of int): One case per seed and dimension. Cases without text are left out
            for form="text".
        dimensions (tuple): The values of q.
        noise (str), feedback (bool): As random_case.
        same (callable, optional): same(folded result, flat result) -> bool. Defaults to ==.
        stop_after (int): Stop after this many disagreements.
    """
    same = same or (lambda a, b: a == b)
    found = []
    for seed in seeds:
        for q in dimensions:
            case = random_case(seed, q, noise=noise, feedback=feedback)
            given = case.folded() if form == "folded" else case.text()
            if given is None:
                continue
            flat = case.flat()
            try:
                expected = flat_function(flat)
                got = folded_function(given, q) if form == "text" else folded_function(given)
                if not same(got, expected):
                    found.append((case, "results differ"))
            except Exception as error:          # one bad case must not hide the others
                found.append((case, f"{type(error).__name__}: {error}"))
            if len(found) >= stop_after:
                return found
    return found
