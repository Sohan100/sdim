"""Flows, against Stim at q = 2 and against dense matrices at q > 2."""

from itertools import product

import numpy as np
import pytest

from sdim import Circuit, gatedata
from sdim._flows import Flow, _Program, flow_generators, has_all_flows, has_flow, solve_flow_measurements
from sdim._pauli import Pauli
from sdim.unitary import generate_h_matrix, generate_p_matrix, weyl_matrix

from ._clifford_circuits import GATES, ONE_QUDIT, TWO_QUDIT, random_gates


def _random_ops(rng, q, n, count, max_records=None):
    names = ONE_QUDIT + (TWO_QUDIT if n > 1 else []) * 2 + ["M", "M_X", "RESET"] + (["MUL"] if q > 2 else [])
    ops, records = [], 0
    for _ in range(count):
        name = str(rng.choice(names))
        if name in ("M", "M_X") and records == max_records:
            continue
        records += name in ("M", "M_X")
        qudits = rng.choice(n, 2 if name in TWO_QUDIT else 1, replace=False).tolist()
        params = {"a": int(rng.integers(1, q))} if name == "MUL" else {}
        ops.append((name, qudits, params))
    return ops, records


def _circuit(q, n, ops):
    circuit = Circuit(n, q)
    for name, qudits, params in ops:
        circuit.add_gate(name, *qudits, **params)
    return circuit


def _random_pauli(rng, q, n, phase=True):
    factors = {k: (int(rng.integers(q)), int(rng.integers(q))) for k in range(n) if rng.random() < 0.6}
    return Pauli(factors, q, int(rng.integers(q)) if phase else 0)


def _product(rng, flows, q, n):
    """A random product of the generators, computed with matrices for its phases."""
    powers = [int(rng.integers(q)) for _ in flows]
    # W(u) of each side times a root of unity, i^k at q = 2 where generators may anticommute.
    roots = 4 if q == 2 else q
    factored = []
    for side in ("input", "output"):
        matrix = np.eye(q ** n)
        factors = {}
        for flow, power in zip(flows, powers):
            pauli = getattr(flow, side)
            matrix = matrix @ np.linalg.matrix_power(_matrix(pauli, n), power)
            for k, (x, z) in pauli.factors.items():
                a, b = factors.get(k, (0, 0))
                factors[k] = (a + power * x, b + power * z)
        base = Pauli(factors, q)
        ratio = np.trace(_matrix(base, n).conj().T @ matrix) / q ** n
        factored.append((factors, int(round(np.angle(ratio) * roots / (2 * np.pi))) % roots))
    (left, p), (right, o) = factored
    difference = (o - p) % roots
    if q == 2:
        assert difference % 2 == 0
        difference //= 2
    sides = [Pauli(left, q), Pauli(right, q, difference)]
    records = {}
    for flow, power in zip(flows, powers):
        for r, v in flow.records.items():
            records[r] = records.get(r, 0) + power * v
    return Flow(input=sides[0], output=sides[1], records=records, dimension=q)


def _matrix(pauli, n):
    q = pauli.dimension
    factors = [(k, x, z) for k, (x, z) in pauli.factors.items()]
    return np.exp(2j * np.pi * pauli.phase / q) * weyl_matrix(q, factors, n)


def _embed(q, n, qudits, gate):
    """The matrix of a gate on the given qudits, qudit 0 being the first tensor factor."""
    dim = q ** n
    out = np.zeros((dim, dim), complex)
    for column, digits in enumerate(product(range(q), repeat=n)):
        inner = 0
        for a in qudits:
            inner = inner * q + digits[a]
        for value in np.flatnonzero(gate[:, inner]):
            new = list(digits)
            rest = int(value)
            for a in qudits[::-1]:
                rest, new[a] = divmod(rest, q)
            out[np.ravel_multi_index(new, (q,) * n), column] += gate[value, inner]
    return out


def _gate_matrix(q, name, params):
    w = np.exp(2j * np.pi / q)
    x = np.roll(np.eye(q), 1, axis=0)
    z = np.diag(w ** np.arange(q))
    simple = {"X": x, "X_INV": x.T, "Z": z, "Z_INV": z.conj(), "H": generate_h_matrix(q),
              "H_INV": generate_h_matrix(q).conj().T, "P": generate_p_matrix(q), "P_INV": generate_p_matrix(q).conj().T}
    if name in simple:
        return simple[name]
    if name == "MUL":
        return np.array([[float(i == params["a"] * j % q) for j in range(q)] for i in range(q)])
    out = np.zeros((q * q, q * q), complex)
    for i, j in product(range(q), repeat=2):
        column = i * q + j
        if name in ("CNOT", "CNOT_INV"):
            out[i * q + (j + (i if name == "CNOT" else -i)) % q, column] = 1
        elif name in ("CZ", "CZ_INV"):
            out[column, column] = w ** ((1 if name == "CZ" else -1) * i * j)
        else:
            out[j * q + i, column] = 1
    return out


def _branches(q, n, ops):
    """[(Kraus operator, outcomes)] over every branch of the circuit."""
    branches = [(np.eye(q ** n, dtype=complex), ())]
    for name, qudits, params in ops:
        if name in ("M", "M_X"):
            h = generate_h_matrix(q)
            projectors = [np.diag(np.eye(q)[m]) for m in range(q)]
            if name == "M_X":
                # sdim's M_X is H_INV, M, H.
                projectors = [h @ p @ h.conj().T for p in projectors]
            steps = [(_embed(q, n, qudits, p), (m,)) for m, p in enumerate(projectors)]
        elif name == "RESET":
            steps = [(_embed(q, n, qudits, np.outer(np.eye(q)[0], np.eye(q)[j])), ()) for j in range(q)]
        else:
            steps = [(_embed(q, n, qudits, _gate_matrix(q, name, params)), ())]
        branches = [(step @ k, outcomes + more) for k, outcomes in branches for step, more in steps]
        branches = [(k, o) for k, o in branches if np.abs(k).max() > 1e-9]
    return branches


def _holds_by_matrices(flow, q, n, branches):
    before, after = _matrix(flow.input, n), _matrix(flow.output, n)
    w = np.exp(2j * np.pi / q)
    for kraus, outcomes in branches:
        shift = sum(v * outcomes[r] for r, v in flow.records.items()) % q
        if not np.allclose(after @ kraus, w ** -shift * kraus @ before):
            return False
    return True


@pytest.mark.parametrize("q", [2, 3, 5])
def test_generators_and_has_flow_against_matrices(q):
    rng = np.random.default_rng(q)
    for trial in range(40 if q < 5 else 12):
        n = int(rng.integers(1, 3))
        ops, records = _random_ops(rng, q, n, int(rng.integers(1, 9)), max_records=2)
        circuit = _circuit(q, n, ops)
        branches = _branches(q, n, ops)
        generators = flow_generators(circuit)
        for flow in generators:
            assert _holds_by_matrices(flow, q, n, branches), (trial, ops, str(flow))
            assert has_flow(circuit, flow), (trial, ops, str(flow))
        # They are independent, and as many as there are flows up to phases.
        assert q ** len(generators) == _count_flows(circuit, q, n, records), (trial, ops)
        for _ in range(5):
            flow = _product(rng, generators, q, n)
            assert has_flow(circuit, flow) and _holds_by_matrices(flow, q, n, branches), (trial, ops, str(flow))
            (solved,) = solve_flow_measurements(circuit, [Flow(input=flow.input, output=flow.output, dimension=q)])
            assert solved is not None
            assert has_flow(circuit, Flow(input=flow.input, output=flow.output, records=solved, dimension=q))
        for _ in range(20):
            flow = Flow(input=_random_pauli(rng, q, n), output=_random_pauli(rng, q, n), dimension=q,
                        records={r: int(rng.integers(q)) for r in range(records)})
            assert has_flow(circuit, flow) == _holds_by_matrices(flow, q, n, branches), (trial, ops, str(flow))


def _count_flows(circuit, q, n, records):
    """The number of (input, output, records), up to phases, that are flows."""
    paulis = [Pauli({k: (v[2 * k], v[2 * k + 1]) for k in range(n)}, q) for v in product(range(q), repeat=2 * n)]
    count = 0
    if q ** (2 * n + records) > 100:
        return q ** len(flow_generators(circuit))
    for output in paulis:
        for chosen in product(range(q), repeat=records):
            for input in paulis:
                flow = Flow(input=input, output=output, records=dict(enumerate(chosen)), dimension=q)
                count += has_flow(circuit, flow, unsigned=True)
    return count


def _to_stim_flow(stim, flow, n):
    letters = {(0, 0): "_", (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}

    def text(pauli):
        return ("-" if pauli.phase else "+") + "".join(letters[pauli.factors.get(k, (0, 0))] for k in range(n))

    return stim.Flow(input=stim.PauliString(text(flow.input)), output=stim.PauliString(text(flow.output)),
                     measurements=sorted(flow.records))


def _from_stim_flow(flow):
    def pauli(string):
        factors = {k: {1: (1, 0), 2: (1, 1), 3: (0, 1)}[string[k]] for k in range(len(string)) if string[k]}
        return Pauli(factors, 2, 1 if string.sign == -1 else 0)

    records = {}
    for r in flow.measurements_copy():
        records[r] = records.get(r, 0) + 1
    return Flow(input=pauli(flow.input_copy()), output=pauli(flow.output_copy()), records=records)


def test_equals_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(5)
    for trial in range(1000):
        n = int(rng.integers(1, 6))
        ops, _ = _random_ops(rng, 2, n, int(rng.integers(1, 30)))
        ours = _circuit(2, n, ops)
        theirs = stim.Circuit()
        theirs.append("I", range(n))
        for name, qudits, _ in ops:
            stim_name = {"M": "M", "M_X": "MX", "RESET": "R"}.get(name) or GATES[name][0]
            theirs.append(stim_name, qudits)
        mine = flow_generators(ours)
        stims = theirs.flow_generators()
        assert len(mine) == len(stims), (trial, ops)
        assert theirs.has_all_flows([_to_stim_flow(stim, f, n) for f in mine]), (trial, ops)
        assert has_all_flows(ours, [_from_stim_flow(f) for f in stims]), (trial, ops)
        records = theirs.num_measurements
        for _ in range(4):
            flow = Flow(input=_random_pauli(rng, 2, n), output=_random_pauli(rng, 2, n),
                        records=[r for r in range(records) if rng.random() < 0.3])
            assert has_flow(ours, flow) == theirs.has_flow(_to_stim_flow(stim, flow, n)), (trial, ops, str(flow))


@pytest.mark.parametrize("q", [7, 65537, 2147483629])
def test_large_dimensions(q):
    """The generators (sparse rows) pass has_flow (one dense sweep), and a wrong phase fails."""
    rng = np.random.default_rng(q % 999)
    for _ in range(30):
        n = int(rng.integers(1, 5))
        ops, _ = _random_ops(rng, q, n, int(rng.integers(1, 25)))
        circuit = _circuit(q, n, ops)
        generators = flow_generators(circuit)
        assert has_all_flows(circuit, generators)
        for flow in generators:
            wrong = Flow(input=flow.input, output=Pauli(flow.output.factors, q, flow.output.phase + 1),
                         records=flow.records, dimension=q)
            assert not has_flow(circuit, wrong)
            assert has_flow(circuit, wrong, unsigned=True)
        solved = solve_flow_measurements(circuit, [Flow(input=f.input, output=f.output, dimension=q)
                                                   for f in generators])
        for flow, records in zip(generators, solved):
            assert has_flow(circuit, Flow(input=flow.input, output=flow.output, records=records, dimension=q))


def test_text_and_refusals():
    flow = Flow("X0*Z1^2 -> w^1*Y0 + rec[0] + 2*rec[-1]", 3)
    assert str(flow) == "X0*Z1^2 -> w^1*Y0 + 2*rec[-1] + rec[0]"
    assert Flow(str(flow), 3) == flow
    circuit = Circuit(1, 3)
    circuit.add_gate("M", 0)
    assert has_flow(circuit, "Z0 -> Z0") and has_flow(circuit, "Z0 -> I + rec[0]")
    assert has_flow(circuit, "I -> Z0 + 2*rec[-1]")
    assert not has_flow(circuit, "X0 -> X0")
    assert solve_flow_measurements(circuit, ["Z0 -> I", "X0 -> X0"]) == [{0: 1}, None]
    with pytest.raises(ValueError, match="no record"):
        has_flow(circuit, "Z0 -> I + rec[3]")
    with pytest.raises(ValueError, match="qudit 4"):
        has_flow(circuit, "Z4 -> Z4")
    with pytest.raises(ValueError, match="a flow is written"):
        has_flow(circuit, "Z0")


@pytest.mark.parametrize("q", [2, 3])
def test_many_flows_at_once_agree_with_one_at_a_time(q):
    rng = np.random.default_rng(q)
    for _ in range(100):
        n = int(rng.integers(2, 6))
        circuit = Circuit(n, q)
        for name, qudits in random_gates(rng, n, int(rng.integers(1, 25))):
            circuit.add_gate(name, *qudits)
            if rng.random() < 0.15:
                circuit.add_gate(str(rng.choice(["M", "M_X", "RESET"])), int(rng.integers(n)))
        flows = flow_generators(circuit)
        flows = flows * (150 // len(flows) + 1)
        # Spoil some of them, in the output or in the sign.
        for i in rng.choice(len(flows), 20, replace=False):
            flow = flows[i]
            factors = dict(flow.output.factors)
            phase = flow.output.phase
            if rng.random() < 0.5:
                factors[int(rng.integers(n))] = (1, int(rng.integers(q)))
            else:
                phase += 1
            flows[i] = Flow(dimension=q, input=flow.input, output=Pauli(factors, q, phase), records=flow.records)
        for unsigned in (False, True):
            single = [has_flow(circuit, flow, unsigned=unsigned) for flow in flows]
            assert has_all_flows(circuit, flows, unsigned=unsigned) == all(single)
            assert _Program(circuit).holds(flows, unsigned).tolist() == single


def test_flow_text_as_stim_writes_it():
    """A record may stand where the output is, with or without a minus, and 1 is the identity."""
    assert Flow("Z0 -> rec[0]", 3) == Flow("Z0 -> I + rec[0]", 3)
    assert Flow("Z0 -> -rec[0]", 3) == Flow("Z0 -> I + 2*rec[0]", 3)
    assert Flow("Z0 -> -2*rec[0] + rec[1]", 5) == Flow("Z0 -> I + 3*rec[0] + rec[1]", 5)
    assert Flow("1 -> -rec[0]") == Flow("I -> -I + rec[0]")
    assert Flow("Z0 -> X0 - rec[0]", 5) == Flow("Z0 -> X0 + 4*rec[0]", 5)
    assert Flow("Z0 -> X0 + rec[1] - 2*rec[-1]", 5) == Flow("Z0 -> X0 + rec[1] + 3*rec[-1]", 5)
    assert Flow("Z0 -> rec[0] - rec[1]", 3) == Flow("Z0 -> I + rec[0] + 2*rec[1]", 3)
    assert Flow("X0^-1 -> Z0", 5) == Flow("X0^4 -> Z0", 5)
    assert Flow("1 -> _X xor rec[0]") == Flow("I -> X1 + rec[0]")
    assert Flow("-X_Z -> 1") == Flow("-X0*Z2 -> I")
    assert Flow("X -> -1") == Flow("X0 -> -I") and Flow("X -> +1") == Flow("X0 -> I")
    assert Flow("Z -> rec[0] xor rec[1]") == Flow("Z0 -> I + rec[0] + rec[1]")
    circuit = Circuit(1, 2)
    circuit.add_gate("RESET", 0)
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    assert has_flow(circuit, "1 -> -rec[0]") and not has_flow(circuit, "1 -> rec[0]")


def test_sweeps_and_numbered_observables_are_refused(monkeypatch):
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", True)
    monkeypatch.setattr(gatedata, "_OBSERVABLE_PARTS", True)
    swept, numbered = Circuit(1, 3), Circuit(1, 3)
    swept.add_gate("SWEEP", 0, index=0, pauli="X")
    numbered.add_gate("LOGICAL_OBSERVABLE", index=0, pauli="Z0")
    for circuit, words in ((swept, "flows does not support SWEEP"), (numbered, "flows does not support LOGICAL_OBS")):
        with pytest.raises(ValueError, match=words):
            flow_generators(circuit)
        with pytest.raises(ValueError, match=words):
            has_flow(circuit, "Z0 -> Z0")
