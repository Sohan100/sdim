"""
Joint laws of decisions in circuits that read their records in every way (`_busy_circuits`), against the state vector:
`decision_model`, its sampler and `sdim.port`, with and without noise.
"""
from __future__ import annotations

import collections

import numpy as np
import pytest

from sdim import Circuit
from sdim.magic import MagicCircuitError, compile_decision_sampler, decision_model
from sdim.port import Consume, compile_segment

from ._busy_circuits import busy_circuit, compare, is_coset, joint_law, related_circuit
from .test_port_decisions import _p_value


@pytest.mark.parametrize("d, n, noise, count", (
    (2, 1, 0, 400), (2, 2, 0.3, 250), (2, 4, 0, 150), (3, 1, 0, 500), (3, 2, 0.3, 250), (3, 3, 0, 150), (3, 4, 0, 100),
    (5, 1, 0, 300), (5, 2, 0.3, 100), (5, 3, 0, 100), (7, 1, 0, 200), (7, 2, 0.3, 60)))
def test_every_way_follows_the_state_vector(d, n, noise, count):
    kinds: collections.Counter = collections.Counter()
    for seed in range(count):
        drawn = busy_circuit(d, n, seed, noise, 700 if noise else 3200)
        if drawn is not None:
            kind, p = compare(*drawn, seed, 2000)
            kinds[kind] += 1
            assert p > 1e-7, seed
    assert kinds["served"] > 5 and kinds["born"] > 1, kinds


@pytest.mark.parametrize("d, count", ((2, 400), (3, 400), (5, 250), (7, 100)))
def test_dependent_detectors_and_repeated_decisions(d, count):
    kinds: collections.Counter = collections.Counter()
    for seed in range(count):
        kind, p = compare(*related_circuit(d, seed), seed, 2000)
        kinds[kind] += 1
        assert p > 1e-7, seed
    assert kinds["served"] > 50 and kinds["born"] > 5, kinds


def _at_q3(names: str) -> Circuit:
    c = Circuit(1, 3)
    for name in names.split():
        c.add_gate(name, 0)
    return c


@pytest.mark.parametrize("names", ("H M M_X T X T H_INV M", "H M M_X T T H_INV M", "H M M_X T X T H_INV M M"))
def test_a_born_difference_of_two_coins_at_q3(names):
    """
    Each decision is a coin, and the difference of the last two readings has a law that is not uniform.

    The form of the difference is that of the axis kappa = (1, 1). With half of its entry off the diagonal it has the
    same rank at q = 3 and another image, and the test of Theorem 24.6 would miss the difference.
    """
    c = _at_q3(names)
    records = sum(op.name in ("M", "M_X") for op in c.operations)
    law = joint_law(c, [f"rec[{k}]" for k in range(records)])
    assert not is_coset(law, 3)
    with pytest.raises(MagicCircuitError) as error:
        decision_model(c, list(range(records)))
    assert error.value.code == "BORN_DECISION"
    with pytest.raises(MagicCircuitError):
        compile_decision_sampler(c, list(range(records)))
    for k in range(records):
        c.add_gate("DECISION", index=k, rec=k - records)
    rows = compile_segment(c, Consume(decisions=True)).run(20_000, seed=2).decisions
    assert _p_value(rows, law) > 1e-6
    shift = np.bincount((rows[:, 2] - rows[:, 1]) % 3, minlength=3) / len(rows)
    assert np.abs(shift - 1 / 3).max() > 0.1


def test_a_born_record_at_q5():
    """One record with a law that is not uniform, whose form has an entry off the diagonal as well."""
    c = Circuit(1, 5)
    for name in "H T M_X T T T X T_INV H M".split():
        c.add_gate(name, 0)
    law = joint_law(c, ["rec[1]"])
    assert max(law.values()) > 0.3 and compare(c, ["rec[1]"], 1, 20_000)[0] == "born"


def test_a_born_combination_in_a_mixed_order_at_q3():
    """The gates T_INV and P in a row turn the axis, and the decisions are not in the order of the records."""
    c, exprs = _at_q3("H_INV M H M H T_INV P M_X"), ["rec[1]", "rec[2]", "rec[0]"]
    assert not is_coset(joint_law(c, exprs), 3) and compare(c, exprs, 1, 20_000)[0] == "born"


def test_the_noiseless_test_is_exact():
    """A circuit without noise is refused exactly when its law is not uniform on a coset, and `compare` asks for both."""
    refused = 0
    for d, count in ((3, 700), (5, 350), (7, 200)):
        for seed in range(1000, 1000 + count):
            drawn = busy_circuit(d, 1, seed, 0, 1000)
            if drawn is None:
                continue
            c, exprs = drawn
            try:
                decision_model(c, exprs)
                flat = True
            except MagicCircuitError as error:
                if error.code != "BORN_DECISION":
                    continue
                flat = False
                refused += 1
            assert is_coset(joint_law(c, exprs), d) == flat, (d, seed)
    assert refused > 100
