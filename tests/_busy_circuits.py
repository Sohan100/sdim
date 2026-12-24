"""
Random circuits that read their records in every way, for the joint laws of decisions.

A record is measured again right after it, read through a feed-forward, declared twice, and declared as a multiple
and as a sum. The decisions come in a mixed order. Fixed Paulis and P stand beside the T gates.
"""
from __future__ import annotations

import re

import numpy as np

from sdim import Circuit
from sdim.magic import MagicCircuitError, compile_decision_sampler, decision_model
from sdim.port import Consume, compile_segment

from . import _statevector as sv
from .test_magic_decisions import _fault_sets, _places, _totals, _unit_rows
from .test_port_decisions import _p_value

BORN = ("QUBIT_ROTATED_DECISION", "BORN_DECISION")


def busy_circuit(d: int, n: int, seed: int, noise: float = 0.0, most: int = 3200):
    """(circuit, expressions of the decisions), or None for a draw with no record or with more than `most` outcomes."""
    rng = np.random.default_rng((d, n, seed))
    c, records, checks = Circuit(n, d), 0, []
    for a in range(n):
        if rng.random() < 0.85:
            c.add_gate("H", a)
    names = ["T", "T", "T_INV", "M", "M_X", "again", "H", "H_INV", "X", "Z", "P", "FEEDBACK", *["CNOT", "CZ"] * (n > 1),
             *["N1"] * (noise > 0)]
    for _ in range(int(rng.integers(5, 9)) + 3 * n):
        name, a = str(rng.choice(names)), int(rng.integers(n))
        if name in ("CNOT", "CZ"):
            c.add_gate(name, a, (a + int(rng.integers(1, n))) % n)
        elif name == "FEEDBACK":
            if records:
                c.add_gate(name, a, rec=-int(rng.integers(1, records + 1)), pauli=str(rng.choice(["X", "Z"])))
        elif name == "N1":
            if len(_places(c)) < 2:
                c.add_gate(name, a, prob=noise)
        elif name in ("M", "M_X", "again"):
            twice = name == "again"
            name = str(rng.choice(["M", "M_X"])) if twice else name
            for _ in range(1 + twice):
                c.add_gate(name, a)
            records += 1 + twice
            if twice and rng.random() < 0.5:
                checks.append(f"rec[{records - 1}] + {d - 1}*rec[{records - 2}]")
        else:
            c.add_gate(name, a)
    if not records or d ** records > most:
        return None
    if noise:
        for text in checks[:1]:
            c.add_gate("DETECTOR", expr=text)
    exprs = [f"rec[{k}]" for k in rng.permutation(records)]
    a, b = (int(k) for k in rng.integers(records, size=2))
    more = [f"rec[{a}]", f"{2 % d or 1}*rec[{a}]"] + ([f"rec[{a}] + {int(rng.integers(1, d))}*rec[{b}]"] if a != b else [])
    for text in more:
        exprs.insert(int(rng.integers(len(exprs) + 1)), text)
    return c, exprs


def joint_law(c, exprs, faults=(), with_noise: bool = False) -> dict:
    """The exact law of (detector and observable shifts, values of the decisions) as {tuple: p}."""
    d = c.dimension
    reference = sv.reference_record(c)
    dets, obs = sv.detectors(c)
    reads = [eval(f"lambda rec: ({text})", {}) for text in exprs]
    out: dict = {}
    for rec, p in sv.record_law(c, faults, with_noise=with_noise, max_branches=2_000_000).items():
        shift = [(int(f(rec)) - int(f(reference))) % d for f in (*dets, *obs)]
        key = (*shift, *(int(f(rec)) % d for f in reads))
        out[key] = out.get(key, 0.0) + p
    return out


def _relative(points, base, d: int) -> list:
    return [[(a - b) % d for a, b in zip(point, base)] for point in points]


def is_coset(law: dict, d: int) -> bool:
    """Whether a law {tuple: p} is uniform on a coset."""
    keys = [k for k, p in law.items() if p > 1e-9]
    basis = sv._row_reduce(_relative(keys, keys[0], d), d, len(keys[0]))
    return len(keys) == d ** len(basis) and max(abs(law[k] * len(keys) - 1) for k in keys) < 1e-6


def check_law(law: dict, coset, d: int) -> None:
    """Fails unless a law {tuple: p} is the uniform law of a `CosetLaw`."""
    keys = [k for k, p in law.items() if p > 1e-9]
    n = len(keys[0])
    assert max([-1, *coset.offset, *(t for row in coset.basis for t in row)]) < n
    basis = sv._row_reduce([[row.get(j, 0) for j in range(n)] for row in coset.basis], d, n)
    offset = [coset.offset.get(j, 0) for j in range(n)]
    assert len(keys) == d ** len(basis), "the support has another size"
    assert max(abs(law[k] * len(keys) - 1) for k in keys) < 1e-6, "the law is not uniform"
    assert len(sv._row_reduce([*basis, *_relative(keys, offset, d)], d, n)) == len(basis), "an outcome is not in the coset"


def compare(c, exprs, seed: int, shots: int = 4000, sets: int = 6) -> tuple:
    """
    Compares every way to the decisions with the state vector: the law of `decision_model` without a fault and for some
    faults, the samples of `compile_decision_sampler`, and those of `sdim.port` in both routes, which takes the
    decisions that are one record.

    Returns:
        tuple: ("served", "born" or the code of another refusal, the least p value of the samples). A law or a shot that is
            wrong raises.
    """
    d, places = c.dimension, _places(c)
    try:
        dm = decision_model(c, exprs)
    except MagicCircuitError as error:
        if error.code not in BORN:
            return error.code, 1.0
        dm = None
    law = joint_law(c, exprs, with_noise=True)
    drawn = []
    if dm is not None:
        rows, targets = _unit_rows(c, exprs), len(next(iter(law)))
        for fs in [(), *(_fault_sets(c, d, len(places), seed, pairs=2)[1:sets] if places else ())]:
            faults = [sv.Fault(*places[p], x, z) for p, x, z in fs]
            check_law(joint_law(c, exprs, faults), dm._law(*_totals(rows, fs, d, targets)), d)
        values = compile_decision_sampler(c, exprs, seed=seed).sample(shots)
        drawn.append((np.concatenate([np.asarray(part, dtype=np.int64) for part in values], axis=1), law))
    elif not places and d > 2:
        assert not is_coset(law, d), "a law that is uniform on a coset is refused"
    declared, single = Circuit(c.num_qudits, d), []
    declared.operations.extend(c.operations)
    for k, text in enumerate(exprs):
        if re.fullmatch(r"rec\[\d+\]", text):
            declared.add_gate("DECISION", index=len(single), rec=text)
            single.append(k)
    few, first = {}, len(next(iter(law))) - len(exprs)
    for key, p in law.items():
        key = (*key[:first], *(key[first + k] for k in single))
        few[key] = few.get(key, 0.0) + p
    for groups in (False, True):
        r = compile_segment(declared, Consume(detectors=True, observables=True, decisions=True, groups=groups)).run(shots, seed=seed)
        drawn.append((np.concatenate([r.detectors, r.observables, r.decisions], axis=1).astype(np.int64), few))
    least = 1.0
    for rows, exact in drawn:
        if len(exact) == 1:
            assert (rows == np.array(next(iter(exact)))).all()
        else:
            least = min(least, _p_value(rows, exact))
    return "born" if dm is None else "served", least
