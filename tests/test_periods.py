"""
sdim._periods.find_periods: the loops of a circuit written without them.  A loop that is found is
written out again and compared, call by call, with the circuit, by code that shares nothing with the
search.  Circuits are lists of add_gate calls (name, qudit arguments, parameters).
"""
import functools
import random
import re

import numpy as np
import pytest

from sdim import Circuit, _periods, stim_io
from sdim._periods import Period
from sdim.circuit import _NATIVE_STORE, _OperationStore, operations_of
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim
from tests._timing import cpu_clock, growth_exponent

PRIMES = (2, 3, 5, 7, 65537, 2147483629)
# The circuits here are small, so the limit on rows is off.
find_periods = functools.partial(_periods.find_periods, min_rows=0)
_REC = re.compile(r"rec\[(-?\d+)\]")


def circuit_of(calls, n, q=2):
    circuit = Circuit(n, q)
    for name, args, params in calls:
        circuit.add_gate(name, *args, **params)
    return circuit


def _measured(name, args):
    if name not in ("M", "M_X"):
        return 0
    return len(args[0]) if isinstance(args[0], list) else 1


def lookbacks(calls):
    """Each call with its measurement records counted back from it."""
    out, records = [], 0
    for name, args, params in calls:
        params = dict(params)
        if "expr" in params:
            params["expr"] = _REC.sub(
                lambda m: f"rec[{int(m[1]) - (records if int(m[1]) >= 0 else 0)}]", params["expr"])
        if name == "FEEDBACK" and params["rec"] >= 0:
            params["rec"] -= records
        # A list of one qudit is the same call as the qudit alone.
        out.append((name, tuple(a[0] if isinstance(a, list) and len(a) == 1 else a for a in args), params))
        records += _measured(name, args)
    return out


def written_out(relative, periods):
    """The calls with every loop's body taken `count` times in place of the calls it stands for."""
    out, done = [], 0
    for period in periods:
        assert isinstance(period, Period)
        assert period.start >= done and period.length >= 1 and period.count >= 2
        body = relative[period.start:period.start + period.length]
        body = written_out(body, period.body)
        out += relative[done:period.start]
        for k in range(period.count):
            for name, args, params in body:
                if "coords" in params and period.shift and k:        # round 0 is as written
                    params = dict(params, coords=tuple(v + k * s for v, s in zip(params["coords"], period.shift)))
                out.append((name, args, params))
        done = period.start + period.length * period.count
    assert done <= len(relative)
    return out + relative[done:]


def check(calls, n, q=2, min_saved=8):
    """find_periods on the circuit of the calls, its result written out and compared."""
    circuit = circuit_of(calls, n, q)
    periods = find_periods(circuit, min_saved=min_saved)
    assert type(circuit.__dict__["operations"]) is _OperationStore     # not read as a list
    relative = lookbacks(calls)
    assert written_out(relative, periods) == relative
    return periods


def saved(periods):
    """The calls the loops leave out, inner loops in each round included once."""
    return sum((p.count - 1) * p.length + saved(p.body) for p in periods)


def repetition(q, d, rounds, p=0.001, prob_of_round=None):
    """A repetition code memory: d data qudits 0..d-1, d - 1 ancillas."""
    data, ancillas = list(range(d)), list(range(d, 2 * d - 1))
    calls = [("RESET", (data + ancillas,), {})]
    records, rounds_at = 0, []
    for r in range(rounds):
        rounds_at.append(len(calls))
        prob = p if prob_of_round is None else prob_of_round(r)
        calls.append(("N1", (data,), {"prob": prob}))
        for i, a in enumerate(ancillas):
            calls.append(("CNOT", (i, a), {}))
            calls.append(("CNOT_INV" if q > 2 else "CNOT", (i + 1, a), {}))
        for a in ancillas:
            calls.append(("M", (a,), {}))
            records += 1
        for i in range(d - 1):
            here = records - (d - 1) + i
            expr = f"rec[{here}]" if r == 0 else f"rec[{here}] + {q - 1}*rec[{here - (d - 1)}]"
            calls.append(("DETECTOR", (), {"expr": expr}))
        calls.append(("RESET", (ancillas,), {}))
        calls.append(("TICK", (), {}))
    calls.append(("M", (data,), {}))
    records += d
    for i in range(d - 1):
        calls.append(("DETECTOR", (), {"expr": f"rec[{records - d + i}] + rec[{records - d + i + 1}]"}))
    calls.append(("LOGICAL_OBSERVABLE", (), {"expr": f"rec[{records - 1}]"}))
    return calls, 2 * d - 1, rounds_at


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("rounds", [3, 4, 7, 50])
def test_repetition_code_rounds(q, rounds):
    d = 5
    calls, n, at = repetition(q, d, rounds)
    periods = check(calls, n, q)
    round_calls = at[2] - at[1]
    assert len(periods) == 1
    found = periods[0]
    # Rounds 1 to rounds - 1 are equal. The first round's detectors read one record only.
    assert found.length == round_calls and found.count >= rounds - 2
    assert at[0] < found.start <= at[1]


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("d, rounds", [(3, 1000), (9, 200), (25, 11)])
def test_long_and_wide(q, d, rounds):
    calls, n, at = repetition(q, d, rounds)
    periods = check(calls, n, q)
    assert len(periods) == 1
    assert periods[0].length == at[2] - at[1] and periods[0].count >= rounds - 2


@pytest.mark.parametrize("rounds", [1, 2])
def test_too_few_rounds(rounds):
    calls, n, _ = repetition(2, 9, rounds)
    assert check(calls, n) == ()


def test_two_loops():
    first, n, _ = repetition(2, 7, 30, p=0.001)
    second, _, _ = repetition(2, 7, 40, p=0.002)
    records = sum(_measured(name, args) for name, args, _ in first)
    second = [(name, args, {k: _REC.sub(lambda m: f"rec[{int(m[1]) + records}]", v) if k == "expr" else v
                            for k, v in params.items()}) for name, args, params in second]
    periods = check(first + second, n)
    assert [p.count >= rounds - 2 for p, rounds in zip(periods, (30, 40))] == [True, True]
    assert len(periods) == 2


@pytest.mark.parametrize("inner, outer", [(20, 10), (100, 3), (3, 50)])
def test_nested_loops(inner, outer):
    body = [("H", (0,), {}), ("CNOT", (0, 1), {})] * inner
    body += [("M", (1,), {}), ("DETECTOR", (), {"expr": "rec[-1]"}), ("P", (2,), {}), ("SWAP", (1, 2), {}),
             ("N1", (0,), {"prob": 0.25}), ("TICK", (), {})] * 1
    calls = [("RESET", ([0, 1, 2],), {})] + body * outer
    periods = check(calls, 3, min_saved=4)
    assert saved(periods) >= (outer - 1) * len(body) - len(body)
    if inner >= 20:
        assert len(periods) == 1 and periods[0].length == len(body)
        assert periods[0].body and periods[0].body[0].length == 2
        assert periods[0].body[0].count >= inner - 1


@pytest.mark.parametrize("change", ["probability", "target", "gate", "lookback", "absolute", "extra", "param_name"])
def test_near_miss(change):
    """One round differs in one thing: no loop goes through it."""
    rounds, middle = 40, 20
    calls, n, at = repetition(2, 5, rounds)
    block = calls[at[middle]:at[middle + 1]]
    index = {name: at[middle] + i for i, (name, _, _) in enumerate(block)}
    detector = index["DETECTOR"]
    if change == "probability":
        calls[at[middle]] = ("N1", calls[at[middle]][1], {"prob": 0.001 + 1e-12})
    elif change == "target":
        calls[index["CNOT"]] = ("CNOT", (0, calls[index["CNOT"]][1][1]), {})
    elif change == "gate":
        calls[index["CNOT"]] = ("CZ", calls[index["CNOT"]][1], {})
    elif change == "lookback":
        a, b = _REC.findall(calls[detector][2]["expr"])
        calls[detector] = ("DETECTOR", (), {"expr": f"rec[{a}] + rec[{int(b) - 1}]"})
    elif change == "absolute":
        calls[detector] = ("DETECTOR", (), {"expr": "rec[0] + rec[1]"})
    elif change == "extra":
        calls.insert(at[middle], ("X", (0,), {}))
    else:
        calls[at[middle]] = ("N1", calls[at[middle]][1], {"prob": 0.001, "noise_channel": "f"})
    periods = check(calls, n)
    assert periods
    changed = {"extra": at[middle], "probability": at[middle], "param_name": at[middle]}.get(change)
    changed = changed if changed is not None else (detector if change in ("lookback", "absolute") else index["CNOT"])
    for p in periods:
        end = p.start + p.length * p.count
        assert not p.start <= changed < end
    assert saved(periods) >= (rounds - 6) * (at[2] - at[1])


def test_every_round_differs():
    calls, n, _ = repetition(2, 5, 200, prob_of_round=lambda r: 0.001 + r * 1e-9)
    assert check(calls, n) == ()


def test_alternating_rounds():
    calls, n, at = repetition(2, 5, 41, prob_of_round=lambda r: (0.001, 0.002)[r % 2])
    periods = check(calls, n)
    assert len(periods) == 1
    assert periods[0].length == 2 * (at[2] - at[1]) and periods[0].count >= 19


@pytest.mark.parametrize("params", [{"prob": np.float64(0.25)}, {"pauli_probs": {"X": 0.25}},
                                    {"prob": 0.25, "noise_channel": "p"}])
def test_parameter_kinds(params):
    calls = [("N1", (0,), dict(params)), ("H", (0,), {})] * 30
    assert saved(check(calls, 1)) == 58


def test_distributions_compare_by_value():
    same = [("N2", (0, 1), {"prob_dist": np.full(16, 1 / 16)}), ("CNOT", (0, 1), {})]
    assert saved(check_arrays(same * 20)) == 38
    other = np.full(16, 1 / 16)
    other[:2] = (2 / 16, 0)
    calls = same * 10 + [("N2", (0, 1), {"prob_dist": other}), ("CNOT", (0, 1), {})] + same * 10
    periods = check_arrays(calls)
    assert all(not p.start <= 20 < p.start + p.length * p.count for p in periods) and saved(periods) == 36


def check_arrays(calls):
    """check for calls with array parameters, which == does not compare."""
    periods = find_periods(circuit_of(calls, 2))
    plain = [(name, args, {k: tuple(v.tolist()) for k, v in params.items()}) for name, args, params in calls]
    assert written_out(plain, periods) == plain
    return periods


def test_coordinates_move_by_a_constant():
    def calls_of(times):
        calls = []
        for t in times:
            calls += [("M", (0,), {}), ("DETECTOR", (), {"expr": "rec[-1]", "coords": (1.0, t)}),
                      ("DETECTOR", (), {"expr": "rec[-1]", "coords": (3.0, t)}), ("H", (0,), {})]
        return calls
    periods = check(calls_of(range(30)), 1)
    assert [(p.start, p.length, p.count, p.shift) for p in periods] == [(0, 4, 30, (0.0, 1.0))]
    # A jump in time ends the loop, and another begins after it.
    periods = check(calls_of([*range(15), *range(40, 55)]), 1)
    assert [(p.start, p.count, p.shift) for p in periods] == [(0, 15, (0.0, 1.0)), (60, 15, (0.0, 1.0))]
    # One detector of a round moving by something else is no loop at all.
    calls = calls_of(range(30))
    calls = [(name, args, dict(params, coords=(3.0, 2 * params["coords"][1]))
              if params.get("coords", (0,))[0] == 3.0 else params) for name, args, params in calls]
    assert check(calls, 1) == ()


def test_feedback_and_other_annotations():
    body = [("M", (0,), {}), ("FEEDBACK", (1,), {"rec": -1, "pauli": "X"}), ("H", (0,), {})]
    assert saved(check(body * 40, 2)) == 39 * 3
    absolute = []
    for r in range(40):
        absolute += [("M", (0,), {}), ("FEEDBACK", (1,), {"rec": r, "pauli": "X"}), ("H", (0,), {})]
    assert saved(check(absolute, 2)) >= 38 * 3
    fixed = [("M", (0,), {})] + [("FEEDBACK", (1,), {"rec": 0, "pauli": "X"}), ("M", (0,), {})] * 40
    assert check(fixed, 2) == ()


def test_calls_that_cannot_match():
    # An index into rec that is not a literal, and a record that does not exist.
    for expr in ("rec[len(rec) - 1]", "rec[-10**6]", "rec[99999]"):
        calls = [("M", (0,), {}), ("DETECTOR", (), {"expr": expr}), ("H", (0,), {})] * 20
        circuit = circuit_of(calls, 1)
        assert find_periods(circuit) == ()


def test_short_circuits():
    assert find_periods(Circuit(1)) == ()
    for count in range(1, 12):
        calls = [("H", (0,), {})] * count
        periods = check(calls, 1, min_saved=1)
        assert saved(periods) == (count - 1 if count > 1 else 0)


def test_list_and_store_agree():
    calls, n, _ = repetition(3, 5, 30)
    # One operand per call, so that a list of instructions has the same rows.
    flat = []
    for name, args, params in calls:
        if args and isinstance(args[0], list):
            flat += [(name, (a,), params) for a in args[0]]
        else:
            flat.append((name, args, params))
    stored = circuit_of(flat, n, 3)
    listed = circuit_of(flat, n, 3)
    assert isinstance(listed.operations, list)
    assert find_periods(listed) == find_periods(stored) != ()
    assert type(operations_of(stored)) is _OperationStore


@pytest.mark.parametrize("q", [2, 3, 2147483629])
def test_record_sums_kept_as_numbers(q):
    """Detectors appended as numbers, as a text reader makes them, with absolute records."""
    def built(times, odd_one=None, as_text=()):
        circuit = Circuit(2, q)
        store = operations_of(circuit)
        for r in range(times):
            circuit.add_gate("M" if r % 2 else "M_X", 0)
            records = [-1, -2] if r else [-1]
            coefs = [1, q - 1 if r != odd_one else 1][:len(records)]
            gate = circuit.gate_data.get_gate_id("DETECTOR")
            head = (circuit.gate_data, gate, "DETECTOR", "DETECTOR", ("expr",), (None,))
            if r in as_text:
                # rec[-k] of the r + 1 records before the detector
                circuit.add_gate("DETECTOR", expr=" + ".join(
                    f"rec[{r + 1 + k}]" if c == 1 else f"{c}*rec[{r + 1 + k}]" for k, c in sorted(zip(records, coefs))))
            else:
                store._append_terms(head, None, records, coefs, q, r + 1)
            circuit.add_gate("H", 1)
        return circuit

    found = find_periods(built(40))
    assert len(found) == 1 and found[0].length == 6 and found[0].count >= 18
    # The same sums written as text, in half of the rounds, are the same rows.
    assert find_periods(built(40, as_text=range(20, 40))) == found
    if q > 2:
        for period in find_periods(built(40, odd_one=20)):
            assert not period.start <= 61 < period.start + period.length * period.count


def test_rows_read_through_blocks():
    """A row whose tuple was read is kept apart from the arrays."""
    calls, n, _ = repetition(2, 5, 20)
    circuit = circuit_of(calls, n)
    want = find_periods(circuit)
    operations_of(circuit).blocks[40]
    assert operations_of(circuit).odd
    assert find_periods(circuit) == want != ()


def test_a_circuit_with_loops_is_left_alone():
    circuit = Circuit(2)
    store = operations_of(circuit)
    store._open_loop(100)
    circuit.add_gate("H", 0)
    store._close_loop()
    assert find_periods(circuit) == ()
    assert store.folded


def test_the_circuit_is_not_changed():
    calls, n, _ = repetition(2, 5, 20)
    circuit, other = circuit_of(calls, n), circuit_of(calls, n)
    find_periods(circuit)
    circuit.add_gate("H", 0)        # no view of the arrays is left behind
    other.add_gate("H", 0)
    assert str(circuit) == str(other) and circuit.operations == other.operations


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("rounds", [2, 3, 30, 1000])
def test_stim_text_read_flat(q, rounds, monkeypatch):
    """The Python reader of from_stim unrolls REPEAT: the loop is found again. The native one keeps it."""
    text = f"""
        R 0 1 2 3 4
        CX 0 3 1 3 1 4 2 4
        MR 3 4
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        REPEAT {rounds - 1} {{
            X_ERROR(0.001) 0 1 2
            CX 0 3 1 3 1 4 2 4
            MR 3 4
            DETECTOR rec[-2] rec[-4]
            DETECTOR rec[-1] rec[-3]
        }}
        M 0 1 2
        DETECTOR rec[-3] rec[-2] rec[-5]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """
    kept = from_stim(text, q)
    if operations_of(kept).folded:
        assert find_periods(kept) == ()
    monkeypatch.setattr(stim_io, "_from_stim_native", lambda *args: None)
    circuit = from_stim(text, q)
    assert not operations_of(circuit).folded and str(circuit) == str(kept)
    periods = find_periods(circuit)
    if rounds < 3:
        assert periods == ()
        return
    assert len(periods) == 1 and periods[0].count >= rounds - 2
    relative = lookbacks(_calls_of(circuit))
    assert written_out(relative, periods) == relative


def _calls_of(circuit):
    """The store's calls of a circuit as (name, qudits, params), read without the search's code."""
    out = []
    for controls, targets, gate_id, kind, params, *_ in operations_of(circuit)._tuples():
        name = circuit.gate_data.get_gate_name(gate_id)
        args = (controls,) if kind & 1 else ()
        if kind & 2:
            args += (targets,)
        out.append((name, args, dict(params)))
    return out


@pytest.mark.parametrize("task", ["repetition_code:memory", "surface_code:rotated_memory_x",
                                  "surface_code:rotated_memory_z"])
@pytest.mark.parametrize("distance, rounds", [(3, 5), (5, 5), (3, 100)])
def test_generated_codes(task, distance, rounds):
    stim = pytest.importorskip("stim")
    text = str(stim.Circuit.generated(task, distance=distance, rounds=rounds,
                                      after_clifford_depolarization=0.001,
                                      before_measure_flip_probability=0.002).flattened())
    circuit = from_stim(text)
    periods = find_periods(circuit)
    assert len(periods) == 1 and periods[0].count >= rounds - 2
    calls = _calls_of(circuit)
    relative = lookbacks(calls)
    assert written_out(relative, periods) == relative
    # The written-out loop, with lookbacks in its text, has the error model of the circuit.
    again = circuit_of(written_out(relative, periods), circuit.num_qudits)
    assert str(DetectorErrorModel.from_circuit(again)) == str(DetectorErrorModel.from_circuit(circuit))


def _random_calls(rng):
    """Few gates and qudits, so that accidental repeats are common, with planted loops in loops."""
    n = rng.randint(2, 4)

    def call(records):
        pick = rng.randrange(8)
        if pick == 0:
            return ("H", (rng.randrange(n),), {})
        if pick == 1:
            return ("CNOT", tuple(rng.sample(range(n), 2)), {})
        if pick == 2:
            return ("N1", (rng.randrange(n),), {"prob": rng.choice([0.125, 0.25])})
        if pick == 3:
            return ("M", (rng.sample(range(n), rng.randint(1, 2)),), {})
        if pick == 4 and records:
            return ("DETECTOR", (), {"expr": f"rec[-{rng.randint(1, min(records, 3))}]"})
        if pick == 5 and records:
            return ("DETECTOR", (), {"expr": f"rec[{rng.randrange(min(records, 2))}]"})
        if pick == 6:
            return ("TICK", (), {})
        return ("X", (rng.randrange(n),), {})

    def block(depth, records):
        calls = []
        for _ in range(rng.randint(1, 4)):
            if depth < 2 and rng.random() < 0.4:
                body = block(depth + 1, records)
                calls += body * rng.randint(2, 12)
            else:
                calls += [call(records) for _ in range(rng.randint(1, 6))]
        return calls

    calls = [("M", (0,), {})] * 3 + block(0, 3) * rng.choice([1, 1, 3, 9])
    return calls, n, rng.choice([2, 3, 5])


@pytest.mark.parametrize("seed", range(300))
def test_random_circuits(seed):
    rng = random.Random(seed)
    calls, n, q = _random_calls(rng)
    check(calls, n, q, min_saved=rng.choice([1, 2, 8]))


@pytest.mark.parametrize("loops", [False, True])
def test_time_is_linear(loops):
    def seconds(size):
        rng = random.Random(1)
        if loops:
            calls, n, _ = repetition(2, 5, size // 25)
        else:
            n = 20
            calls = [("CNOT", tuple(rng.sample(range(n), 2)), {}) for _ in range(size)]
        circuit = circuit_of(calls, n)
        start = cpu_clock()
        for _ in range(3):
            find_periods(circuit)
        return cpu_clock() - start

    exponent, _ = growth_exponent(seconds, (20_000, 40_000, 80_000, 160_000), 1.35)
    assert exponent < 1.35, exponent


def test_an_observable_is_never_in_a_body():
    round_ = [("H", (0,), {}), ("CNOT", (0, 1), {}), ("M", (0,), {}), ("DETECTOR", (), {"expr": "rec[-1]"})]
    observable = ("LOGICAL_OBSERVABLE", (), {"expr": "rec[-1]"})
    calls = round_ * 30 + [observable] + round_ * 20
    periods = check(calls, 2)
    assert [(p.start, p.length, p.count) for p in periods] == [(0, 4, 30), (121, 4, 20)]
    # One observable in every round leaves no loop.
    assert check((round_ + [observable]) * 40, 2, min_saved=1) == ()


def test_small_circuits_are_not_searched():
    for rows, found in ((900, False), (20000, True)):
        circuit = circuit_of([("H", (0,), {})] * rows, 1)
        assert bool(_periods.find_periods(circuit)) is found


def screened_cases(seed):
    """Circuits with and without loops: random ones, and ones made of a few rounds with changes."""
    rng = random.Random(seed)
    calls, n, q = _random_calls(rng)
    yield calls, n, q
    round_ = [("H", (0,), {}), ("N1", (1,), {"prob": 0.01}), ("M", (0,), {}), ("DETECTOR", (), {"expr": "rec[-1]"}),
              ("CNOT", (0, 1), {})]
    made = []
    for r in range(rng.randrange(1, 30)):
        this = list(round_)
        if rng.random() < 0.1:
            this[1] = ("N1", (1,), {"prob": rng.random()})
        if rng.random() < 0.1:
            this.insert(rng.randrange(len(this)), ("Z", (rng.randrange(2),), {}))
        made += this * rng.choice((1, 1, 2))
    yield made, 2, 2


@pytest.mark.parametrize("seed", range(400))
def test_the_screen_never_hides_a_loop(seed):
    native = _NATIVE_STORE[0]
    if native is None:
        circuit_of([("H", (0,), {})], 1)
        native = _NATIVE_STORE[0]
    if native is None:
        pytest.skip("needs sdim._native")
    for calls, n, q in screened_cases(seed):
        store = operations_of(circuit_of(calls, n, q))
        for min_saved in (1, 8, 40):
            with store:
                if store.pending:
                    store._pack()
                if not native.periods_maybe(store, min_saved, _periods._OBSERVABLE, _periods._RECORD_GATES):
                    assert _periods._search(_periods._from_arrays(store), min_saved) == ()


@pytest.mark.parametrize("tail", range(0, 40, 3))
def test_a_loop_at_the_end_is_found(tail):
    """A loop that leaves out just enough rows, after rows that hold none, has a probe inside it."""
    rng = random.Random(tail)
    head = [("H", (rng.randrange(50),), {}) for _ in range(150 + tail)]
    body = [("H", (50,), {}), ("CNOT", (50, 51), {}), ("X", (51,), {}), ("Z", (50,), {}), ("H", (51,), {})]
    periods = check(head + body * 11, 52, min_saved=40)
    assert saved(periods) >= 40


def test_pending_calls_stay_pending():
    """Without sdim._native the calls are a list until something needs arrays. The search does not."""
    circuit = circuit_of([("H", (0,), {}), ("N1", (0,), {"prob": 0.25})] * 40, 1)
    store = operations_of(circuit)
    before = len(store.rows), len(store.pending)
    assert saved(find_periods(circuit)) == 78
    if _NATIVE_STORE[0] is None:
        assert (len(store.rows), len(store.pending)) == before


@pytest.mark.parametrize("index", [2 ** 70, -2 ** 70])
def test_indices_beyond_int64(index):
    circuit = Circuit(4, 2)
    for _ in range(30):
        circuit.add_gate("H", index)
        circuit.add_gate("H", 1)
    assert find_periods(circuit) == ()


@pytest.mark.parametrize("expr", ["rec[-0]", "2*rec[-0]"])
def test_minus_zero_is_record_zero(expr):
    calls = [("RESET", (0,), {}), ("N1", (0,), {"prob": 0.1, "noise_channel": "f"}), ("M", (0,), {}),
             ("DETECTOR", (), {"expr": expr})] * 6
    assert find_periods(circuit_of(calls, 1, 3)) == ()


@pytest.mark.parametrize("name", ["FEEDBACK", "DECISION"])
@pytest.mark.parametrize("rec", [np.int64(0), True, "rec[0]"])
def test_records_that_are_not_ints_match_nothing(name, rec):
    """Set by hand in a list of instructions; add_gate does not make them."""
    call = (name, (1,), {"rec": -1, "pauli": "X"}) if name == "FEEDBACK" else (name, (), {"index": 0, "rec": -1})
    circuit = circuit_of([("M", (0,), {}), call] * 20, 2)
    assert find_periods(circuit) != ()
    for op in circuit.operations:
        if op.gate_id in (_periods._FEEDBACK, _periods._DECISION):
            op.params["rec"] = rec
    assert find_periods(circuit) == ()


@pytest.mark.parametrize("coords", [(2 ** 53, 2 ** 53 + 1), ((1, 2), "12"), (("1",), ("2",)),
                                    (np.longdouble(1), np.longdouble(2))])
def test_coords_that_floats_do_not_hold(coords):
    calls = []
    for k in range(20):
        calls += [("H", (0,), {}), ("M", (0,), {}), ("DETECTOR", (), {"expr": "rec[-1]", "coords": coords[k % 2]})]
    assert find_periods(circuit_of(calls, 1)) == ()


def test_rounds_with_probabilities_of_their_own(monkeypatch):
    """Where every probability differs the search gives up without the exact columns."""
    calls = []
    for r in range(200):
        calls += [("H", (0,), {}), ("N1", (0,), {"prob": (r + 1) / 1000}), ("M", (0,), {}),
                  ("DETECTOR", (), {"expr": "rec[-1]"})]
    circuit = circuit_of(calls, 1)
    with monkeypatch.context() as patched:
        patched.setattr(_periods._Rows, "columns", lambda self: pytest.fail("made the columns"))
        assert find_periods(circuit) == ()
    # One probability for half of the rounds is a loop again.
    same = [(n, a, {"prob": 0.25} if n == "N1" and i < 400 else p) for i, (n, a, p) in enumerate(calls)]
    assert saved(check(same, 1)) == 99 * 4


def _as_text(calls):
    return [repr(call) for call in calls]


def _detector(coords):
    return ("DETECTOR", (), {"expr": "rec[-1]", "coords": (coords,)})


def test_coords_are_checked_from_where_the_loop_starts():
    """
    The first loop takes a round of the second, which then starts later.  Its coords are sums from the
    new start: 0.1 + 5 * 0.1 is not 6 * 0.1.
    """
    calls = [("M", (0,), {})] + [_detector(0.0), ("H", (0,), {}), ("H", (0,), {})] * 100 + [("H", (0,), {})]
    for k in range(1, 30):
        calls += [_detector(k * 0.1)] + [("H", (0,), {})] * 3
    relative = lookbacks(calls)
    periods = find_periods(circuit_of(calls, 1))
    assert len(periods) >= 2
    assert _as_text(written_out(relative, periods)) == _as_text(relative)


@pytest.mark.parametrize("values", [(-0.0, -0.0), (0.0, -0.0), (-0.0, 0.0)])
def test_minus_zero_coords_stay(values):
    """A written-out round would print 0.0 where the circuit has -0.0."""
    calls = [("M", (0,), {})]
    for k in range(40):
        calls += [_detector(values[k % 2]), ("H", (0,), {})]
    relative = lookbacks(calls)
    periods = find_periods(circuit_of(calls, 1))
    assert _as_text(written_out(relative, periods)) == _as_text(relative)


def test_a_loop_beside_rounds_with_probabilities_of_their_own():
    """Most rounds differ, so the sample rows do, and a short loop among them is still found."""
    def round_(p):
        return [("H", (0,), {}), ("N1", (0,), {"prob": p}), ("M", (0,), {}), ("DETECTOR", (), {"expr": "rec[-1]"})]

    own = [x for r in range(300) for x in round_((r + 1) / 1000)]
    calls = own[:600] + round_(0.5) * 80 + own[600:]     # a loop must save an eighth of the rows
    assert saved(check(calls, 1)) == 79 * 4


@pytest.mark.parametrize("seed", range(600))
def test_both_row_readers_find_the_same_loops(seed):
    """The C++ build reads the arrays, the build without it the calls."""
    rng = random.Random(seed)
    calls, n, q = _random_calls(rng)
    cases = [(calls, n, q), *screened_cases(seed + 1000)]
    body, rounds, extra = cases[-1][0][:rng.randint(2, 9)], rng.randint(2, 30), []
    for r in range(rounds):
        extra += body + [("N1", (1,), {"prob": rng.random() if rng.random() < 0.5 else 0.25})]
    cases.append((cases[-1][0] + extra, 2, 2))
    for calls, n, q in cases:
        store = operations_of(circuit_of(calls, n, q))
        if store.pending and _NATIVE_STORE[0] is None:
            pytest.skip("needs sdim._native")
        for min_saved in (1, 8, 40):
            with store:
                if store.pending:
                    store._pack()
                arrays = _periods._search(_periods._from_arrays(store), min_saved)
                tuples = _periods._search(_periods._from_tuples(store._tuples()), min_saved)
            assert repr(arrays) == repr(tuples)
