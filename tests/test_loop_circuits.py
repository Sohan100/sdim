"""
The random circuits with loops of tests/_loop_circuits.py: the three forms of a case are one program,
every case has an error model, and the comparison reports what differs.  Then the loops found in the
written-out cases (sdim._periods).
"""
import numpy as np
import pytest

from sdim import Circuit, Program, magic
from sdim import _periods
from sdim.circuit import operations_of
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim
from tests import _loop_circuits as loops
from tests.test_periods import written_out

DIMENSIONS = (2, 3, 5)
CASES = range(150)


def model(circuit):
    return DetectorErrorModel.from_circuit(circuit)


def calls_of(circuit):
    return [(op.gate_id, op.qudit_index, op.target_index,
             {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in (op.params or {}).items()})
            for op in circuit.operations]


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("noise", ["none", "text", "all"])
@pytest.mark.parametrize("feedback", [False, True])
def test_folded_is_the_written_out_circuit(q, noise, feedback):
    for seed in CASES:
        case = loops.random_case(seed, q, noise=noise, feedback=feedback)
        folded = case.folded()
        store = operations_of(folded)
        assert store.folded == any(isinstance(step, loops._Loop) for step in case.program)
        assert calls_of(folded) == calls_of(case.flat()), case


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("noise", ["none", "text", "all"])
def test_every_case_has_an_error_model(q, noise):
    """The model refuses a detector or observable that is random without noise."""
    for seed in CASES:
        case = loops.random_case(seed, q, noise=noise)
        found = model(case.flat())
        assert found.num_observables == case.observables
        if noise == "none":
            assert not len(found.mechanisms), case


@pytest.mark.parametrize("q", DIMENSIONS)
def test_feedback_text_reads_as_the_same_calls(q):
    for seed in CASES:
        case = loops.random_case(seed, q, noise="none", feedback=True)
        read, flat = from_stim(case.text(), q), case.flat()
        for name in ("M", "M_X", "FEEDBACK", "DETECTOR", "LOGICAL_OBSERVABLE"):
            wanted = loops_gate(name)
            assert ([c[3] for c in calls_of(read) if c[0] == wanted]
                    == [c[3] for c in calls_of(flat) if c[0] == wanted]), case


@pytest.mark.parametrize("q", DIMENSIONS)
def test_detectors_stay_deterministic_with_feedback(q):
    """sdim.magic runs FEEDBACK, and refuses a detector that is random without noise."""
    with_feedback = 0
    for seed in range(100):
        case = loops.random_case(seed, q, noise="none", feedback=True)
        flat = case.flat()
        with_feedback += any(step.kind == "feedback" for step in loops._steps(case.program))
        shots = magic.compile_sampler(flat, seed=seed).sample(20)
        assert not np.any(shots[0]) and not np.any(shots[1]), case
    assert with_feedback > 30


@pytest.mark.parametrize("q", DIMENSIONS)
def test_text_is_the_same_program(q):
    for seed in CASES:
        case = loops.random_case(seed, q)
        text = case.text()
        assert text is not None
        read = from_stim(text, q)
        assert loops.same_model(model(read), model(case.flat())), case


def test_noiseless_detectors_are_zero():
    for seed in range(60):
        case = loops.random_case(seed, 3, noise="none")
        circuit = case.flat()
        detectors, observables = Program(circuit).sample_detectors(20)
        assert not np.any(detectors) and not np.any(observables), case


def test_what_the_cases_cover():
    seen = {"nested": 0, "deep": 0, "once": 0, "cross": 0, "observable in loop": 0, "feedback": 0,
            "several": 0, "reset in loop": 0, "no loop": 0, "detector": 0, "long": 0, "two": 0}

    def depth(nodes):
        return max((1 + depth(node.body) for node in nodes if isinstance(node, loops._Loop)), default=0)

    def walk(nodes, inside):
        for node in nodes:
            if isinstance(node, loops._Loop):
                seen["once"] += node.count == 1
                per_round = sum(s.kind == "measure" for s in loops._unrolled(node.body))
                for step in loops._steps(node.body):
                    seen["cross"] += step.kind == "detector" and any(-k > per_round for k, _ in step.terms)
                walk(node.body, True)
            else:
                seen["observable in loop"] += inside and node.kind == "observable" and bool(node.terms)
                seen["feedback"] += inside and node.kind == "feedback"
                seen["reset in loop"] += inside and node.name == "RESET"
                seen["detector"] += node.kind == "detector" and bool(node.terms)
                seen["two"] += node.kind == "detector" and len(node.terms) == 2

    for seed in range(300):
        case = loops.random_case(seed, feedback=True)
        deep = depth(case.program)
        seen["nested"] += deep >= 2
        seen["deep"] += deep >= 3
        seen["no loop"] += deep == 0
        seen["several"] += sum(isinstance(node, loops._Loop) for node in case.program) >= 2
        seen["long"] += len(case.flat().operations) > 300
        walk(case.program, False)
    assert all(count >= 10 for count in seen.values()), seen


def test_the_comparison_reports_differences():
    seeds = range(40)
    assert loops.disagreements(model, model, seeds=seeds, same=loops.same_model) == []
    assert loops.disagreements(lambda text, q: model(from_stim(text, q)), model, seeds=seeds, same=loops.same_model,
                               form="text") == []

    def one_round_short(circuit):
        store = operations_of(circuit)
        gates = np.frombuffer(bytes(store.rows), dtype=np.int32).reshape(-1, 8)[:, 0]
        for row in np.flatnonzero(gates == -1):
            at = 32 * int(row) + 16
            count = int.from_bytes(store.rows[at:at + 8], "little")
            store.rows[at:at + 8] = max(0, count - 1).to_bytes(8, "little")
        return model(circuit)

    found = loops.disagreements(one_round_short, model, seeds=seeds, same=loops.same_model)
    assert found and found[0][0].seed in seeds


@pytest.mark.parametrize("q", DIMENSIONS)
def test_loops_found_in_the_written_out_cases(q):
    """What sdim._periods finds in a written-out case, written out again, is the case."""
    found = 0
    for seed in range(200):
        flat = loops.random_case(seed, q).flat()
        periods = _periods.find_periods(flat, min_saved=2, min_rows=0)
        found += bool(periods)
        records, relative = 0, []
        for name, qudit, target, params in calls_of(flat):
            if name in (loops_gate("DETECTOR"), loops_gate("LOGICAL_OBSERVABLE")):
                parts = [part.split("rec[") for part in params["expr"].split(" + ") if "rec" in part]
                params = [(coef, int(rec[:-1]) - records) for coef, rec in parts]
            elif name == loops_gate("FEEDBACK"):
                params = dict(params, rec=params["rec"] - records)
            relative.append((name, (qudit, target), {"value": params}))
            records += name in (loops_gate("M"), loops_gate("M_X"))
        assert written_out(relative, periods) == relative, seed
    assert found > 40


def loops_gate(name):
    return Circuit(1).gate_data.get_gate_id(name)
