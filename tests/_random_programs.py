"""
A small dense simulator and random programs, for exact laws of circuits made of parts. Test support only.

A program is a list of tuples, such as ("H", 0), ("M_X", 1), ("N1", 0, {(1, 0): 0.1}) or ("DETECTOR", [(2, 1), (1, 3)]),
where a record is a pair (coefficient, how many records back). `Run` works on this list alone and takes nothing from
sdim, so a wrong join, loop, file or port shows as a wrong law. It follows all outcomes and all Paulis of the noise.
"""
from __future__ import annotations

import collections
import itertools

import numpy as np
from scipy.stats import chi2

from sdim import Circuit

RECORDS = ("DETECTOR", "LOGICAL_OBSERVABLE", "DECISION")
STIM = {"P": "S", "P_INV": "S_DAG", "H_INV": "H", "T_INV": "T_DAG", "CNOT": "CX", "M_X": "MX", "RESET": "R"}


class TooLarge(Exception):
    pass


def _gates(d: int) -> dict:
    w, k = np.exp(2j * np.pi / d), np.arange(d)
    x = np.zeros((d, d), dtype=complex)
    x[(k + 1) % d, k] = 1
    out = {"X": x, "Z": np.diag(w ** k), "H": w ** np.outer(k, k) / np.sqrt(d), "P": np.diag(w ** (k * (k - 1) // 2 % d))}
    if d == 2:
        out["P"], out["T"] = np.diag([1, 1j]), np.diag([1, np.exp(1j * np.pi / 4)])
    elif d == 3:
        out["T"] = np.diag(np.exp(2j * np.pi / 9 * np.array([0, 1, -1])))
    else:
        out["T"] = np.diag(w ** (k ** 3 * pow(6, -1, d) % d))
    return {**out, **{name + "_INV": u.conj().T for name, u in out.items()}}


class Run:
    """psi[b] is the state of branch b with the root of its weight, records[b] its records, noise[b] its Paulis."""

    def __init__(self, d: int, n: int, program: list, most: int = 1_500_000):
        self.d, self.gates, self.declared = d, _gates(d), []
        self.psi = np.zeros((1,) + (d,) * n, dtype=complex)
        self.psi[(0,) * (n + 1)] = 1
        self.records = np.zeros((1, 0), dtype=int)
        self.noise = np.zeros((1, 0), dtype=int)
        for op in program:
            self._apply(*op)
            if self.psi.size > most:
                raise TooLarge
        self.weight = (abs(self.psi) ** 2).reshape(len(self.psi), -1).sum(1)

    @staticmethod
    def _on(psi, u, a):
        return np.moveaxis(np.tensordot(psi, u, axes=([a + 1], [1])), -1, a + 1)

    def _pauli(self, x: int, z: int):
        return np.linalg.matrix_power(self.gates["X"], x) @ np.linalg.matrix_power(self.gates["Z"], z)

    def _apply(self, name, *args):
        d = self.d
        if name in self.gates:
            self.psi = self._on(self.psi, self.gates[name], args[0])
        elif name in ("CNOT", "CZ"):
            a, b = args
            psi = np.moveaxis(self.psi, (a + 1, b + 1), (0, -1)).copy()
            for v in range(1, d):
                psi[v] = psi[v] @ np.linalg.matrix_power(self.gates["X" if name == "CNOT" else "Z"], v).T
            self.psi = np.moveaxis(psi, (0, -1), (a + 1, b + 1))
        elif name == "M_X":
            self._apply("H_INV", args[0])
            self._apply("M", args[0])
            self._apply("H", args[0])
        elif name in ("M", "RESET"):
            psi, parts = np.moveaxis(self.psi, args[0] + 1, 1), []
            for v in range(d):
                live = (abs(psi[:, v]) ** 2).reshape(len(psi), -1).sum(1) > 1e-13
                after = np.zeros_like(psi[live])
                after[:, v if name == "M" else 0] = psi[live, v]
                records = self.records[live]
                if name == "M":
                    records = np.hstack([records, np.full((len(records), 1), v)])
                parts.append((after, records, self.noise[live]))
            psi, self.records, self.noise = map(np.concatenate, zip(*parts))
            self.psi = np.moveaxis(psi, 1, args[0] + 1)
        elif name == "FEEDBACK":
            a, back, pauli = args
            for v in range(1, d):
                on = self.records[:, -back] == v
                self.psi[on] = self._on(self.psi[on], np.linalg.matrix_power(self.gates[pauli], v), a)
        elif name == "N1":
            a, table = args
            paulis = [(1 - sum(table.values()), (0, 0)), *((p, pauli) for pauli, p in table.items())]
            parts = [(self._on(self.psi, p ** 0.5 * self._pauli(*pauli), a), self.records,
                      np.hstack([self.noise, np.full((len(self.noise), 1), i)]))
                     for i, (p, pauli) in enumerate(paulis) if p > 1e-12]
            self.psi, self.records, self.noise = map(np.concatenate, zip(*parts))
        elif name in RECORDS:
            self.declared.append((name, self._places(args[0]), args[1:]))
        else:
            assert name == "PAULI_EXPECTATION"
            index, paulis, frame = args
            self.declared.append((name, self._places(frame), (index, paulis)))

    def _places(self, terms):
        return [(c, self.records.shape[1] - back) for c, back in terms]

    def _value(self, terms):
        return sum((c * self.records[:, k] for c, k in terms), np.zeros(len(self.records), dtype=int)) % self.d

    def laws(self) -> dict:
        """
        {Paulis of the noise: {values: probability}}, with the shifts of the detectors, then of the observables, and
        the values of the decisions. The probabilities of all of them add up to 1. None if a detector is random.
        """
        quiet, columns = ~self.noise.any(axis=1), []
        for kind in RECORDS[:2]:
            for name, terms, _ in self.declared:
                if name == kind:
                    value = self._value(terms)
                    fixed = np.unique(value[quiet])
                    if len(fixed) > 1:
                        return None
                    columns.append((value - fixed[0]) % self.d)
        decisions = sorted((rest[0], terms) for name, terms, rest in self.declared if name == "DECISION")
        columns += [self._value(terms) for _, terms in decisions]
        values = np.stack(columns, axis=1) if columns else np.zeros((len(self.weight), 0), dtype=int)
        out: dict = {}
        for noise, key, p in zip(map(tuple, self.noise.tolist()), map(tuple, values.tolist()), self.weight.tolist()):
            law = out.setdefault(noise, {})
            law[key] = law.get(key, 0) + p
        return out

    def law(self) -> dict:
        """{values: probability} with the noise."""
        return added(self.laws().values())

    def expectations(self) -> list:
        """The mean of every declared Pauli times w^(its records), with the noise, in the order of the indices."""
        out = []
        for index, paulis, terms in sorted(((*rest, terms) for name, terms, rest in self.declared
                                            if name == "PAULI_EXPECTATION"), key=lambda one: one[0]):
            psi = self.psi
            for a, (x, z) in paulis.items():
                phase = 1j ** (x * z) if self.d == 2 else np.exp(2j * np.pi / self.d * (x * z * (self.d + 1) // 2))
                psi = self._on(psi, phase * self._pauli(x, z), a)
            means = (self.psi.conj() * psi).reshape(len(psi), -1).sum(1)
            out.append((means * np.exp(2j * np.pi / self.d * self._value(terms))).sum())
        return out


def added(laws) -> dict:
    out: dict = {}
    for law in laws:
        for key, p in law.items():
            out[key] = out.get(key, 0) + p
    return out


def _expr(terms) -> str:
    return " + ".join(f"{c}*rec[{-back}]" for c, back in terms)


def circuit(d: int, n: int, program: list) -> Circuit:
    """The program through `add_gate`."""
    c = Circuit(n, d)
    for name, *args in program:
        if name == "N1":
            c.add_gate(name, args[0], pauli_probs=args[1])
        elif name == "FEEDBACK":
            c.add_gate(name, args[0], rec=-args[1], pauli=args[2])
        elif name == "DECISION":
            c.add_gate(name, index=args[1], rec=-args[0][0][1])
        elif name in RECORDS:
            c.add_gate(name, expr=_expr(args[0]))
        elif name == "PAULI_EXPECTATION":
            index, paulis, frame = args
            text = "*".join(f"X{a}^{x}*Z{a}^{z}" for a, (x, z) in paulis.items()).replace("^0", "^" + str(d))
            c.add_gate(name, index=index, pauli=text, **({"expr": _expr(frame)} if frame else {}))
        else:
            c.add_gate(name, *args)
    return c


def stim_text(program: list, expectations: bool = True) -> str:
    """The program as the text that xtim and `from_stim` read, at q = 2."""
    lines, observables = [], 0
    for name, *args in program:
        if name == "N1":
            a, table = args
            line = "PAULI_CHANNEL_1({}, {}, {}) {}".format(*(table.get(key, 0.0) for key in ((1, 0), (1, 1), (0, 1))), a)
        elif name == "FEEDBACK":
            line = f"C{args[2]} rec[{-args[1]}] {args[0]}"
        elif name in RECORDS:
            line = {"DETECTOR": "DETECTOR", "LOGICAL_OBSERVABLE": f"OBSERVABLE_INCLUDE({observables})"}.get(name)
            line = line or f"DECISION({args[1]})"
            observables += name == "LOGICAL_OBSERVABLE"
            line += "".join(f" rec[{-back}]" for _, back in args[0])
        elif name == "PAULI_EXPECTATION":
            if not expectations:
                continue
            line = f"PAULI_EXPECTATION({args[0]}) " + "*".join("IXZY"[x + 2 * z] + str(a) for a, (x, z) in args[1].items())
            line += "".join(f" rec[{-back}]" for _, back in args[2])
        else:
            line = " ".join([STIM.get(name, name), *map(str, args)])
        lines.append(line)
    return "\n".join(lines) + "\n"


def renamed(program: list, name_of: dict) -> list:
    """The program on other qudits."""
    out = []
    for name, *args in program:
        if name in ("CNOT", "CZ"):
            args = [name_of[a] for a in args]
        elif name not in (*RECORDS, "PAULI_EXPECTATION"):
            args = [name_of[args[0]], *args[1:]]
        out.append((name, *args))
    return out


def gates(rng, d: int, n: int, length: int, records: int = 1, noise: int = 1, before: int = 0, kept: int | None = None) -> tuple:
    """
    (program, its records): random gates with at most this many records and noise gates. Feedback reads up to `before`
    records of an earlier part. The qudit `kept` holds a T state and gets only gates and noise that `undone` takes back.
    """
    out, made, noisy = [], 0, 0
    for _ in range(length):
        k, a = rng.random(), rng.randrange(n) if kept is None or rng.random() < 0.5 else kept
        others = [b for b in range(n) if b != a]
        if k > 0.86:
            if noisy < noise:
                noisy += 1
                first = (rng.randrange(1, d), rng.randrange(d))
                out.append(("N1", a, {first: 0.2, (0, 1): 0.1} if rng.random() < 0.5 else {first: 0.2}))
        elif a == kept:
            out.append((rng.choice(["T", "T", "T_INV", "P", "Z"]), a))
        elif k < 0.12:
            if others:
                out.append((rng.choice(["CZ", "CNOT"]) if kept is None else "CZ", a, rng.choice(others)))
        elif k < 0.3 and kept is None:
            out.append((rng.choice(["T", "T_INV"]), a))
        elif k < 0.6:
            out.append((rng.choice(["H", "H_INV", "P", "X", "Z"]), a))
        elif k < 0.8:
            if made < records:
                made += 1
                out.append((rng.choice(["M", "M_X"]), a))
        elif made + before:
            out.append(("FEEDBACK", a, rng.randint(1, made + before), rng.choice("XZ")))
    return out, made


def undone(program: list, kept: int) -> list:
    """The gates that take a T state back to |+>, and its measurement."""
    out = []
    for name in ("T", "P"):
        left = sum((op[0] == name) - (op[0] == name + "_INV") for op in program if op[1] == kept)
        out += [(name + "_INV" if left > 0 else name, kept)] * abs(left)
    return [*out, ("M_X", kept)]


def checks(rng, d: int, n: int, program: list, count: int, reach: int = 4) -> list:
    """Up to `count` detectors and observables on the last `reach` records of the program."""
    records = Run(d, n, [op for op in program if op[0] != "N1"]).records
    reach = min(reach, records.shape[1])
    forms = np.array(list(itertools.product(range(d), repeat=reach)))[1:]
    if not len(forms):
        return []
    values = forms @ records[:, records.shape[1] - reach:].T % d
    fixed = forms[(values == values[:, :1]).all(axis=1)].tolist()
    return [(rng.choice(RECORDS[:2]), [(c, reach - k) for k, c in enumerate(rng.choice(fixed)) if c])
            for _ in range(count if fixed else 0)]


def _fault_sets(model) -> list:
    """Every set of faults of a model as (probability, faults)."""
    out = [(1.0, [])]
    for m in range(model.num_mechanisms if model is not None else 0):
        p, table = float(model.probability[m]), model.table(m)
        if table is None:
            found = list(itertools.product(range(model.dimension), repeat=len(model.rows(m))))
            weights = np.full(len(found), 1 / len(found))
        else:
            found, weights = table.coefficients.tolist(), table.probabilities / table.probabilities.sum()
        out = [(a * (1 - p), faults) for a, faults in out] + [
            (a * p * float(w), [*faults, (m, c)]) for a, faults in out for w, c in zip(weights, found)]
    return [one for one in out if one[0] > 0]


def model_law(model, frame=None) -> dict:
    """The law of a `DecisionModel` with its noise, from its law for every set of faults."""
    d, n, out = model.dimension, model.num_targets, {}
    for p, faults in _fault_sets(model.model):
        law = model.law(faults, frame=frame)
        offset = np.array([law.offset.get(t, 0) for t in range(n)], dtype=int)
        rows = np.array([[row.get(t, 0) for t in range(n)] for row in law.basis], dtype=int).reshape(len(law.basis), n)
        for coins in itertools.product(range(d), repeat=len(rows)):
            key = tuple(((offset + np.array(coins, dtype=int) @ rows) % d).tolist())
            out[key] = out.get(key, 0) + p / d ** len(rows)
    return out


def model_expectations(model) -> list:
    """The means of the declarations of an `ExpectationModel` with its noise."""
    sets = _fault_sets(model.mechanisms())
    return [sum(p * model.value(k, faults).value for p, faults in sets) for k in range(model.num_expectations)]


def assert_same(found: dict, law: dict) -> None:
    assert max(abs(found.get(key, 0) - law.get(key, 0)) for key in {*found, *law}) < 1e-9, (found, law)


def p_value(rows, law: dict) -> float:
    """The chance of a sample at least this far from its law, 0 for a value that the law excludes."""
    keys = [key for key, p in law.items() if p > 1e-11]
    counts = collections.Counter(map(tuple, np.asarray(rows).astype(int).tolist()))
    if set(counts) - set(keys):
        return 0.0
    expected, seen = np.array([law[key] * len(rows) for key in keys]), np.array([counts[key] for key in keys])
    rare = expected < 5
    expected = np.append(expected[~rare], expected[rare].sum() or [])
    seen = np.append(seen[~rare], seen[rare].sum() if rare.any() else [])
    return float(chi2.sf(((seen - expected) ** 2 / expected).sum(), len(expected) - 1)) if len(expected) > 1 else 1.0
