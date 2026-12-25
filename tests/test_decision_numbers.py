"""A decision whose number comes twice: the later declaration counts, as in xtim."""
from __future__ import annotations

import random

import numpy as np
import pytest

from sdim.magic import BranchedCircuit, MagicCircuitError, compile_decision_sampler, compile_fidelity
from sdim.magic import compile_partitioned_sampler, decision_model
from sdim.port import Consume, compile_segment
from sdim.stim_io import from_stim

from . import _random_programs as rp


def _program(d: int, seed: int) -> tuple:
    """(n, program, the program with the declarations that count). Every record goes into one decision at most."""
    rng = random.Random(f"numbers {d} {seed}")
    n = rng.randint(1, 2)
    program, made = [("H", 0), ("T", 0)], 0
    for _ in range(rng.randint(2, 4 if d < 5 else 3)):
        part, records = rp.gates(rng, d, n, rng.randint(1, 4), 0, 0, made, 0)
        program += [*part, ("H", n - 1), ("M", n - 1), ("DECISION", [(1, 1)], rng.randrange(2))]
        made += records + 1
    last = {op[2]: i for i, op in enumerate(program) if op[0] == "DECISION"}
    return n, program, [op for i, op in enumerate(program) if op[0] != "DECISION" or last[op[2]] == i]


@pytest.mark.parametrize("d", (2, 3, 5))
def test_the_later_declaration_counts(d):
    served = 0
    for seed in range(40):
        n, program, kept = _program(d, seed)
        law, c = rp.Run(d, n, kept).law(), rp.circuit(d, n, program)
        try:
            rp.assert_same(rp.model_law(decision_model(c)), law)
            assert (compile_decision_sampler(c, seed=seed).sample(50)[2]
                    == compile_decision_sampler(rp.circuit(d, n, kept), seed=seed).sample(50)[2]).all()
            served += 1
        except MagicCircuitError as error:
            if error.code not in ("QUBIT_ROTATED_DECISION", "BORN_DECISION"):
                continue                            # an H between two T gates
        rows = compile_segment(c, Consume(decisions=True)).run(1500, seed=1).decisions
        assert rp.p_value(rows, law) > 1e-7
    assert served > 10


def test_loops_and_the_output_of_a_circuit():
    c = from_stim("REPEAT 3 {\nX 0\nM 0\nDECISION(0) rec[-1]\n}\nM 1\nDECISION(1) rec[-1]\nOUTPUT_QUBITS out 1\n")
    assert compile_decision_sampler(c, seed=0).sample(2)[2].tolist() == [[1, 0]] * 2
    assert compile_decision_sampler(from_stim("X 0\nM 0\nDECISION(0) rec[-1]") * 2, seed=0).sample(1)[2].tolist() == [[0]]
    c = from_stim("X 0\nM 0\nDECISION(0) rec[-1]\nM 1\nDECISION(0) rec[-1]\nH 2\nT 2\nOUTPUT_QUBITS out 2\n")
    fidelity = compile_fidelity(c)
    assert fidelity.num_decisions == 1 and fidelity.sample(3, seed=1).decisions.tolist() == [[0]] * 3


def test_blocks_give_each_number_once():
    """A number that comes again in a block is refused, as in xtim. Two blocks that exclude each other may share one."""
    first, second = rp.circuit(3, 1, [("X", 0), ("M", 0), ("DECISION", [(1, 1)], 0)]), rp.circuit(3, 1, [("M", 0), ("DECISION", [(1, 1)], 0)])

    def rows(*blocks, digit=1):
        c = BranchedCircuit(1, 3, 1)
        for on, block in blocks:
            c.add(block) if on is None else c.add_if(0, block, on)
        return compile_partitioned_sampler(c, seed=1).sample(np.array([[digit]]))[2].tolist()

    assert rows((None, first), (None, second)) == [[1]]
    assert rows((0, first), (1, second)) == [[0]] and rows((0, first), (1, second), digit=0) == [[1]]
    for blocks in (((None, first), (1, second)), ((1, first), (None, second)), ((1, first), (1, second)), ((1, first * 2),)):
        with pytest.raises(ValueError, match="DECISION index 0 is declared twice"):
            rows(*blocks)
        assert len(rows(*blocks, digit=2)[0]) <= 1      # the block does not run


def test_live_xtim_has_the_same_laws():
    from ._xtim import run_xtim
    programs = [_program(2, seed) for seed in range(60)]
    theirs = run_xtim("""
        import xtim.port as port
        out = []
        for text in _args['texts']:
            try:
                r = port.compile(text, port.Consume(decisions=True)).run(3000, seed=1)
            except Exception as error:
                out.append(str(error)[:200])
                continue
            keys, counts = np.unique(np.asarray(r.decisions).astype(int), axis=0, return_counts=True)
            out.append([keys.tolist(), counts.tolist()])
        _out(out)
    """, texts=[rp.stim_text(program) for _, program, _ in programs])
    compared = 0
    for (n, _, kept), found in zip(programs, theirs):
        # A circuit without a DECISION(0) has a column of zeros for it in xtim, and none in sdim.
        if not isinstance(found, str):
            numbers = sorted(op[2] for op in kept if op[0] == "DECISION")
            keys = np.array(found[0])
            assert keys.shape[1] == max(numbers) + 1
            rows = np.repeat(keys[:, numbers], found[1], axis=0)
            assert rp.p_value(rows, rp.Run(2, n, kept).law()) > 1e-7
            compared += 1
    assert compared > 40, theirs
