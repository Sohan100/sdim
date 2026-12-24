"""
LOGICAL_OBSERVABLE with an index and with a Pauli product, which are off by default: numbers, signs,
exact laws, the comparison with Stim, the text both ways, and what every route does with them.
"""
import itertools
import pickle
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, gatedata, read_circuit, stim_io, write_circuit
from sdim import dem as dem_module
from sdim import frame_chain
from sdim._observables import has_parts, lowered
from sdim.dem import DetectorErrorModel, _dem_with_gauges
from sdim.gatedata import ObservablePartsError
from sdim.stim_io import from_stim, to_stim
from tests._law import chi_square_test, dem_law
from tests._statevector import gate_matrix, pauli_matrix

BIG = 2147483629


@pytest.fixture(autouse=True)
def parts(monkeypatch):
    monkeypatch.setattr(gatedata, "_OBSERVABLE_PARTS", True)


def _switch_on(patch, name):
    """Turns a stream on. Two of the switches are read when their module loads, so the attribute that keeps them is set."""
    if name == "SDIM_FRAME_CHAIN":
        patch.setattr(frame_chain, "ENABLED", True)
    elif name == "SDIM_DEM_EVENTS":
        patch.setattr(dem_module, "_EVENT_STREAM", True)
    else:
        patch.setenv(name, "1")


def _circuit(q, n, *gates):
    c = Circuit(n, q)
    for name, *args in gates:
        params = args.pop() if args and isinstance(args[-1], dict) else {}
        c.add_gate(name, *args, **params)
    return c


def obs(expr=None, **params):
    return ("LOGICAL_OBSERVABLE", {**({} if expr is None else {"expr": expr}), **params})


def _rows(c):
    return [(m.probability, m.generators) for m in DetectorErrorModel.from_circuit(c).mechanisms]


# --------------------------------------------------------------------------
# Off by default


def test_off_the_two_parameters_are_ignored_as_before(monkeypatch):
    monkeypatch.setattr(gatedata, "_OBSERVABLE_PARTS", False)
    c = _circuit(3, 1, ("N1", 0), ("M", 0), obs("rec[-1]", index=4, pauli="nonsense"))
    assert c.operations[-1].name == "LOGICAL_OBSERVABLE" and c.operations[-1].gate_id == 20
    assert DetectorErrorModel.from_circuit(c).num_observables == 1
    with pytest.raises(ValueError, match="line 1: OBSERVABLE_INCLUDE with Pauli targets is refused"):
        from_stim("OBSERVABLE_INCLUDE(0) X0\n")
    with pytest.raises(ValueError, match="not found"):
        Circuit(1, 3).add_gate(gatedata.OBSERVABLE_PART, index=0)


def test_a_call_seen_while_off_is_not_remembered(monkeypatch):
    monkeypatch.setattr(gatedata, "_OBSERVABLE_PARTS", False)
    for _ in range(3):
        _circuit(3, 1, ("M", 0), obs("rec[-1]", index=4))
    monkeypatch.setattr(gatedata, "_OBSERVABLE_PARTS", True)
    assert has_parts(_circuit(3, 1, ("M", 0), obs("rec[-1]", index=4)))
    monkeypatch.setattr(gatedata, "_OBSERVABLE_PARTS", False)
    assert not has_parts(_circuit(3, 1, ("M", 0), obs("rec[-1]", index=4)))


# --------------------------------------------------------------------------
# Numbers


def test_plain_lines_follow_after_the_largest_index():
    c = _circuit(5, 3, ("M", [0, 1, 2]), obs("rec[-3]", label="a"), obs("rec[-2]", index=2, label="two"),
                 obs("2*rec[-1]"), obs("3*rec[-2] + rec[-1]", index=2), obs(index=0, pauli="Z1"))
    plain, clean, _ = lowered(c, reads=False)
    texts = [op.params["expr"] for op in plain.operations if op.name == "LOGICAL_OBSERVABLE"]
    assert texts == ["0", "0", "4*rec[1] + rec[2]", "rec[0]", "2*rec[2]"] and clean is None
    dem = DetectorErrorModel.from_circuit(c)
    assert dem.num_observables == 5 and dem.observable_labels == ["", "", "two", "a", ""]


def test_joined_and_repeated_circuits_share_an_index():
    c = _circuit(3, 1, ("RESET", 0), ("N1", 0, {"noise_channel": "f", "prob": 0.1}), ("M", 0),
                 obs("rec[-1]", index=0), obs("rec[-1]"))
    twice = DetectorErrorModel.from_circuit(c * 2)
    assert twice.num_observables == 3
    assert [m.generators for m in twice.mechanisms] == [[{0: 1, 1: 1}], [{0: 1, 2: 1}]]
    assert str(DetectorErrorModel.from_circuit(c + c)) == str(twice)
    p = Program(c)
    p.append_circuit(c)
    assert p.sample_detectors(10)[1].shape == (10, 3)
    assert p.sample_detectors(10, method="dem")[1].shape == (10, 3)


def test_sources_name_the_gates_of_the_circuit_as_given():
    noise = ("N1", 0, {"noise_channel": "f", "prob": 0.1})
    c = _circuit(3, 1, obs(index=0, pauli="Z0^-1"), ("I", 0), noise, obs(index=0, pauli="Z0"), ("RESET", 0), noise,
                 ("M", 0), ("DETECTOR", {"expr": "rec[-1]"}))
    assert [m.source for m in DetectorErrorModel.from_circuit(c).mechanisms] == ["N1[f]@1:q0", "N1[f]@4:q0"]


@pytest.mark.parametrize("params, words", [
    ({"pauli": "X0"}, "needs the number"), ({"index": -1}, "index must be"), ({"index": 10 ** 6}, "index must be"),
    ({"index": True}, "index must be"), ({"index": 0, "pauli": "X3"}, "names qudit 3"),
    ({"index": 0, "pauli": "Q0"}, "Q0"), ({"index": 0, "pauli": "X0^3"}, "power"),
])
def test_bad_parameters(params, words):
    with pytest.raises(ValueError, match=words):
        Circuit(2, 3).add_gate("LOGICAL_OBSERVABLE", **params)


def test_composite_dimensions_take_an_index_and_no_pauli():
    c = _circuit(4, 1, ("N1", 0), ("M", 0), obs("rec[-1]", index=1))
    assert Program(c).sample_detectors(5)[1].shape == (5, 2)
    with pytest.raises(ValueError, match="prime dimension only"):
        c.add_gate("LOGICAL_OBSERVABLE", index=0, pauli="X0")


# --------------------------------------------------------------------------
# Values


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, BIG])
def test_signs_are_those_of_the_records(q):
    """The table of sdim._observables: Z0 is the record of M, X0 minus that of M_X, and products add."""
    table = {"X": 0.05, "XZ": 0.1, "Z": 0.15}
    noise = ("N1", 0, {"pauli_probs": table})
    z = _circuit(q, 2, noise, obs(index=0, pauli="Z0"), obs(index=1, pauli="Z0*Z1"), ("M", 0), obs("rec[-1]"))
    minus = "rec[-1]" if q == 2 else "-rec[-1]"
    x = _circuit(q, 2, ("H", 0), noise, obs(index=0, pauli="X0"), obs(index=1, pauli="X0*Z1"), ("M_X", 0), obs(minus))
    for c in (z, x):
        for dem in (DetectorErrorModel.from_circuit(c), _dem_with_gauges(c)):
            assert dem.num_observables == 3 and dem.mechanisms
            for m in dem.mechanisms:
                for g in m.generators:
                    assert len(set(g.values())) <= 1 and set(g) in (set(), {0, 1, 2})
        out = Program(c).sample_detectors(3000)[1]
        assert (out == out[:, :1]).all() and out.any()


@pytest.mark.parametrize("q", [3, 5, BIG])
def test_an_error_moves_the_eigenvalue_by_the_symplectic_form(q):
    rng = random.Random(q)
    for _ in range(20):
        a, b, x, z = [[rng.randrange(q) for _ in range(2)] for _ in range(4)]
        if not any(a) or not any(b) or not any(x + z):
            continue
        pauli = [(j, a[j], b[j]) for j in range(2) if a[j] or b[j]]
        c = Circuit(2, q)
        c.add_gate("LOGICAL_OBSERVABLE", index=0, pauli=[(j, -u, -v) for j, u, v in pauli])
        c.add_gate("N2", 0, 1, pauli_probs={(x[0], z[0], x[1], z[1]): 1.0})
        c.add_gate("LOGICAL_OBSERVABLE", index=0, pauli=pauli)
        shift = sum(b[j] * x[j] - a[j] * z[j] for j in range(2)) % q
        assert (Program(c).sample_detectors(5)[1] == shift).all()
        assert (DetectorErrorModel.from_circuit(c).sample(5, seed=1)[1] == shift).all()


def _embed(matrices, n, d):
    out = np.eye(1)
    for q in range(n):
        out = np.kron(out, matrices.get(q, np.eye(d)))
    return out


def _unitary(name, qudits, n, d):
    if len(qudits) == 1:
        return _embed({qudits[0]: gate_matrix(name, d)}, n, d)
    full = gate_matrix(name, d).reshape((d,) * 4)
    out = np.zeros((d ** n, d ** n), dtype=complex)
    for column in itertools.product(range(d), repeat=n):
        for a, b in itertools.product(range(d), repeat=2):
            row = list(column)
            row[qudits[0]], row[qudits[1]] = a, b
            out[np.ravel_multi_index(row, (d,) * n), np.ravel_multi_index(column, (d,) * n)] = \
                full[a, b, column[qudits[0]], column[qudits[1]]]
    return out


@pytest.mark.parametrize("q", [2, 3, 5])
def test_exact_laws_against_state_vectors(q):
    """
    Every Pauli error of a circuit is applied to the state vector, and each product that the noiseless
    state is an eigenstate of is read from the state as <P> = w^s. Neither frames nor sdim.dem are used.
    """
    n, w = 2, np.exp(2j * np.pi / q)
    zero = np.zeros(q ** n, dtype=complex)
    zero[0] = 1
    for seed in range(6 if q < 5 else 3):
        rng = random.Random(seed)
        gates, noise = [], {}
        for i in range(8):
            name = rng.choice(["H", "P", "CNOT", "CZ"])
            pair = rng.sample(range(n), 2)
            gates.append((name, pair if name in ("CNOT", "CZ") else pair[:1]))
        for i in rng.sample(range(8), 2):
            keys = rng.sample([(x, z) for x in range(q) for z in range(q) if x or z], 3)
            noise[i] = (rng.randrange(n), {k: 0.1 + 0.05 * j for j, k in enumerate(keys)})
        unitaries = [_unitary(name, pair, n, q) for name, pair in gates]

        def states(errors):
            v = zero
            for i, u in enumerate(unitaries):
                v = u @ v
                if i in errors:
                    v = _embed({noise[i][0]: pauli_matrix(q, *errors[i])}, n, q) @ v
                yield v

        def value(v, label):
            m = _embed({j: pauli_matrix(q, *label[2 * j:2 * j + 2]) for j in range(n)}, n, q)
            return np.vdot(v, m @ v)

        clean = list(states({}))
        reads = []
        for i in (4, 7):
            fixed = [label for label in itertools.product(range(q), repeat=2 * n)
                     if any(label) and abs(abs(value(clean[i], label)) - 1) < 1e-9]
            assert len(fixed) == q ** n - 1
            reads += [(i, rng.choice(fixed), k) for k in range(2)]
        c = Circuit(n, q)
        for i, (name, pair) in enumerate(gates):
            c.add_gate(name, *pair)
            if i in noise:
                c.add_gate("N1", noise[i][0], pauli_probs=noise[i][1])
            for at, label, k in reads:
                if at == i:
                    factors = [(j, *label[2 * j:2 * j + 2]) for j in range(n) if any(label[2 * j:2 * j + 2])]
                    c.add_gate("LOGICAL_OBSERVABLE", index=k, pauli=factors)
        law = np.zeros((q, q))
        for faults in itertools.product(*([(i, None, 1 - sum(t.values()))] + [(i, k, p) for k, p in t.items()]
                                          for i, (_, t) in noise.items())):
            vs = list(states({i: k for i, k, _ in faults if k is not None}))
            s = [0, 0]
            for at, label, k in reads:
                ratio = value(vs[at], label) / value(clean[at], label)
                turn = np.angle(ratio) / (2 * np.pi / q)
                assert abs(ratio - w ** round(turn)) < 1e-9
                s[k] = (s[k] + round(turn)) % q
            law[tuple(s)] += np.prod([p for _, _, p in faults])
        dem = DetectorErrorModel.from_circuit(c)
        np.testing.assert_allclose(dem_law(dem), law, atol=1e-9, err_msg=str(seed))
        np.random.seed(seed)
        for det, values in (Program(c).sample_detectors(60_000), dem.sample(60_000, seed=seed)):
            assert chi_square_test(det, values, law).passed, seed


@pytest.mark.parametrize("q", [2, 3, 5, BIG])
def test_both_logicals_of_a_memory_at_once(q):
    """Reading X and Z at the start and the end is two memories, one started and measured in each basis."""
    noise = [("N1", 0, {"pauli_probs": {"X": 0.05, "XZ": 0.1, "Z": 0.15}}), ("CNOT", 1, 0),
             ("N1", 1, {"noise_channel": "f", "prob": 0.1}), ("CNOT_INV", 1, 0), ("M", 1),
             ("DETECTOR", {"expr": "rec[-1]"})]
    both = _circuit(q, 2, obs(index=0, pauli="Z0^-1"), obs(index=1, pauli="X0^-1"), *noise,
                    obs(index=1, pauli="X0"), obs(index=0, pauli="Z0"))
    z = _circuit(q, 2, *noise, ("M", 0), obs("rec[-1]"), obs("0"))
    x = _circuit(q, 2, ("H", 0), *noise, ("M_X", 0), obs("0"), obs("rec[-1]" if q == 2 else "-rec[-1]"))
    model = DetectorErrorModel.from_circuit(both, merge=False)
    keep = {0: lambda t: t != 2, 1: lambda t: t != 1}
    for k, alone in enumerate((z, x)):
        def line(m, only):
            return [g for g in ({t: v for t, v in g.items() if only(t)} for g in m.generators) if g]
        ours = [(m.probability, line(m, keep[k])) for m in model.mechanisms]
        theirs = [(m.probability, line(m, keep[k])) for m in DetectorErrorModel.from_circuit(alone, merge=False).mechanisms]
        assert [m for m in ours if m[1]] == [m for m in theirs if m[1]]


def test_a_read_leaves_the_state_alone():
    """Z0 stays 0 although X0 is read before it, and a random product is random in the frame sampler."""
    c = _circuit(3, 1, obs(index=0, pauli="X0"), ("M", 0), ("DETECTOR", {"expr": "rec[-1]"}))
    det, values = Program(c).sample_detectors(30_000)
    assert not det.any() and abs(np.bincount(values[:, 0], minlength=3) / 30_000 - 1 / 3).max() < 0.02
    with pytest.raises(ValueError, match="not deterministic without noise.*: L0$"):
        DetectorErrorModel.from_circuit(c)


@pytest.mark.parametrize("names", [("SDIM_FRAME_EVENTS",), ("SDIM_RECORD_FILLS",), ("SDIM_FRAME_EVENTS", "SDIM_RECORD_FILLS"),
                                   ("SDIM_FRAME_CHAIN", "SDIM_FRAME_EVENTS")])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_a_read_leaves_the_state_alone_in_every_stream(q, names, monkeypatch):
    """The short ways for few shots start from the circuit alone and would give the ancilla of the reads a random Z."""
    for name in names:
        _switch_on(monkeypatch, name)
    c = _circuit(q, 1, obs(index=0, pauli="X0"), ("M", 0), ("DETECTOR", {"expr": "rec[-1]"}))
    program = Program(c)
    for shots in (1, 20, 512, 513):
        values = []
        for _ in range(-(-60 // shots)):
            for p in (program, Program(c)):
                for det, obs_values in (p.sample_detectors(shots), *p.iter_detectors(shots)):
                    assert det.shape == (shots, 1) and not det.any()
                    values.append(obs_values)
                assert not p.sample_measurements(shots).any()
        assert len(np.unique(np.concatenate(values))) == q         # X0 itself is random


@pytest.mark.parametrize("q", [2, 3])
def test_chunks_dtypes_and_streams(q, monkeypatch):
    c = _circuit(q, 2, obs(index=0, pauli="X0^-1*Z1^-1"), ("N1", [0, 1], {"prob": 0.3}), obs(index=0, pauli="X0*Z1"),
                 ("M", 1), ("DETECTOR", {"expr": "rec[-1]"}))
    np.random.seed(1)
    whole = Program(c).sample_detectors(9000)
    np.random.seed(1)
    parts = list(Program(c).iter_detectors(9000, chunk_size=4096, dtype="auto"))
    assert (np.concatenate([p[1] for p in parts]) == whole[1]).all()
    if q == 2:
        np.random.seed(1)
        packed = Program(c).sample_detectors(9000, bit_packed=True)
        assert (packed[1] == np.packbits(whole[1].astype(np.uint8), axis=1, bitorder="little")).all()
    law = dem_law(DetectorErrorModel.from_circuit(c))
    for name in ("SDIM_FRAME_CHAIN", "SDIM_FRAME_EVENTS"):
        with monkeypatch.context() as patch:
            _switch_on(patch, name)
            assert chi_square_test(*Program(c).sample_detectors(60_000), law).passed, name
            few = [Program(c).sample_detectors(20) for _ in range(1000)]
            assert chi_square_test(*map(np.concatenate, zip(*few, strict=True)), law).passed, name
    monkeypatch.setattr(dem_module, "_BACKWARD", False)
    np.testing.assert_allclose(dem_law(DetectorErrorModel.from_circuit(c)), law, atol=1e-12)


# --------------------------------------------------------------------------
# Every route by name


def _routed(kind, t_gate=False):
    c = Circuit(3, 3)
    c.add_gate("RESET", 0)
    c.add_gate("N1", 0, noise_channel="f", prob=0.3)
    c.add_gate("CNOT", 0, 1)
    if t_gate:
        c.add_gate("T", 2)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", index=1, **({"expr": "rec[-1]"} if kind == "index" else {"pauli": "Z1"}))
    c.add_gate("LOGICAL_OBSERVABLE", expr="2*rec[-1]")
    return c


def _check(values):
    det, values = values
    assert values.shape[1] == 3 and not values[:, 0].any() and det.any()
    assert (values[:, 1] == det[:, 0]).all() and (values[:, 2] == 2 * det[:, 0] % 3).all()


READ = {
    "frame": lambda c: Program(c).sample_detectors(500),
    "one shot": lambda c: [np.concatenate(v) for v in zip(*(Program(c).sample_detectors(1) for _ in range(40)))],
    "chunks": lambda c: next(Program(c).iter_detectors(500)),
    "method dem": lambda c: Program(c).sample_detectors(500, method="dem"),
    "model": lambda c: DetectorErrorModel.from_circuit(c).sample(500, seed=1),
    "unmerged model": lambda c: DetectorErrorModel.from_circuit(c, merge=False).sample(500, seed=1),
    "fast": lambda c: DetectorErrorModel.from_circuit(c).sample(500, seed=1, fast=True),
    "gauges": lambda c: _dem_with_gauges(c).compile_sampler(seed=1).sample(500),
    "text": lambda c: DetectorErrorModel.from_circuit(_written(c)).sample(500, seed=1),
    "pickle": lambda c: Program(pickle.loads(pickle.dumps(c))).sample_detectors(500),
    "list of operations": lambda c: Program(_listed(c)).sample_detectors(500),
}


def _written(c):
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        write_circuit(c, "c.chp", directory=folder)
        again = read_circuit(folder + "/c.chp")
    assert [(op.name, op.params) for op in again.operations] == [(op.name, op.params) for op in c.operations]
    return again


def _listed(c):
    new = Circuit(c.num_qudits, c.dimension)
    new.operations = list(c.operations)
    return new


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("kind", ["index", "pauli"])
@pytest.mark.parametrize("route", READ)
def test_routes_that_read_the_lines(route, kind, native):
    np.random.seed(3)
    if native:
        _check(READ[route](_routed(kind)))
    else:
        with _backend._without_native():
            _check(READ[route](_routed(kind)))


def test_unit_responses():
    for kind in ("index", "pauli"):
        assert dem_module.compile_unit_responses(_routed(kind)).num_observables == 3


@pytest.mark.parametrize("name", ["SDIM_FRAME_CHAIN", "SDIM_FRAME_EVENTS", "SDIM_DEM_EVENTS"])
@pytest.mark.parametrize("kind", ["index", "pauli"])
def test_switched_streams(name, kind, monkeypatch):
    _switch_on(monkeypatch, name)
    for route in ("frame", "one shot", "model", "method dem"):
        _check(READ[route](_routed(kind)))


def test_measurement_samplers_leave_the_products_out():
    for kind in ("index", "pauli"):
        for method in ("frame", "tableau", "phase_space"):
            assert Program(_routed(kind)).sample_measurements(20, method=method).shape == (20, 2)
        p = Program(_routed(kind))
        assert next(p.iter_measurements(20)).shape == (20, 2)
        assert len(p.measurement_results) == 3 and p.stabilizer_tableau.num_qudits == 3


@pytest.mark.parametrize("options", [{"shots": 1}, {"shots": 5}, {"shots": 5, "force_tableau": True}])
def test_simulate(options):
    out = Program(_routed("index")).simulate(**options)
    if options == {"shots": 5}:
        assert len(out[1]["logicals"]) == 3
    with pytest.raises(ValueError, match="simulate does not support LOGICAL_OBSERVABLE with a Pauli product"):
        Program(_routed("pauli")).simulate(**options)


def test_a_start_outside_the_basis_states_is_refused():
    first = Program(_circuit(3, 3, ("H", 0)))
    first.simulate()
    with pytest.raises(ValueError, match="computational basis state"):
        Program(_routed("pauli"), first.stabilizer_tableau).sample_detectors(5)
    assert Program(_routed("index"), first.stabilizer_tableau).sample_detectors(5)[1].shape == (5, 3)
    with pytest.raises(ValueError, match="phase_space"):
        Program(_routed("pauli")).sample_detectors(5, reference="phase_space")


def _refusing():
    from sdim import _magic_branches as branches, _magic_decisions, _magic_expectations, _magic_loop, _magic_operator
    from sdim import _magic_output as output, _magic_tools, dem_legacy, magic, port, wide

    def branched(c):
        branches.BranchedCircuit(3, 3, 1).add_if(0, c)

    return {
        "magic.analyze": magic.analyze, "magic.model": magic.model, "magic.to_dem": magic.to_dem,
        "magic.compile_sampler": magic.compile_sampler, "BranchedCircuit": branched,
        "loop": _magic_loop.compile_loop, "operator": _magic_operator.operator_model,
        "decisions": lambda c: _magic_decisions.decision_model(c, {0: "rec[-1]"}),
        "expectations": lambda c: _magic_expectations.expectation_model(c, ["Z0"]),
        "fidelity": lambda c: output.compile_fidelity(c, [0]), "output state": lambda c: output.output_state(c, [0]),
        "frame": lambda c: output.extract_frame(c, "Z2"), "carried state": lambda c: branches.input_state_of(c, [0]),
        "error rate": lambda c: _magic_tools.postselected_logical_error_rate(c, shots=100),
        "port": lambda c: port.compile_segment(c, port.Consume(detectors=True)),
        "wide": lambda c: wide.compile_sampler(c, dimension=3, seed=1),
        "legacy": dem_legacy.DetectorErrorModel.from_circuit,
    }


@pytest.mark.parametrize("kind", ["index", "pauli"])
@pytest.mark.parametrize("route", sorted(_refusing()))
def test_routes_that_refuse_by_name(route, kind):
    c = _routed(kind, t_gate=route not in ("wide", "legacy"))
    with pytest.raises(ObservablePartsError, match="does not support LOGICAL_OBSERVABLE with index or pauli"):
        _refusing()[route](c)


def test_a_t_gate_is_still_refused_first_by_its_name():
    c = _routed("pauli", t_gate=True)
    for call in (Program, DetectorErrorModel.from_circuit):
        with pytest.raises(ValueError, match="does not support T "):
            call(c)


# --------------------------------------------------------------------------
# Stim


def _stabilizer(stim, lines, rng, n):
    """The targets of a random product of stabilizers of the state after the lines, without its sign."""
    simulator = stim.TableauSimulator()
    simulator.set_num_qubits(n)
    simulator.do(stim.Circuit("\n".join(lines)).without_noise())
    product = stim.PauliString(n)
    for p in rng.sample(simulator.canonical_stabilizers(), rng.randrange(1, n)):
        product *= p
    return [f"{'_XYZ'[product[q]]}{q}" for q in range(n) if product[q]]


def _random_stim_text(stim, rng, n=4, layers=16):
    """Random circuits. Most of the observables read a product that the noiseless state fixes."""
    lines, records, free = [], 0, rng.random() < 0.3
    for _ in range(layers):
        a, b = rng.sample(range(n), 2)
        kind = rng.randrange(9)
        if kind < 3:
            lines.append(rng.choice([f"H {a}", f"S {a}", f"CX {a} {b}", f"CZ {a} {b}", f"SQRT_XX {a} {b}"]))
        elif kind < 5:
            lines.append(rng.choice([f"X_ERROR(0.01) {a}", f"Z_ERROR(0.02) {a}", f"DEPOLARIZE1(0.03) {a}",
                                     f"DEPOLARIZE2(0.04) {a} {b}", f"Y_ERROR(0.015) {a}"]))
        elif kind == 5:
            lines.append(rng.choice([f"R {a}", f"RX {a}"]))
        elif kind == 6:
            lines.append(rng.choice([f"M {a}", f"MX {a}", f"MPP X{a}*X{b}"]))
            records += 1
        else:
            words = _stabilizer(stim, lines, rng, n) if not free else [f"{rng.choice(['', '!'])}{rng.choice('XYZ')}{rng.randrange(n)}" for _ in range(rng.randrange(1, 4))]
            if records and free and rng.random() < 0.4:
                words.insert(rng.randrange(len(words) + 1), f"rec[-{rng.randrange(1, records + 1)}]")
            lines.append(f"OBSERVABLE_INCLUDE({rng.randrange(6)}) " + " ".join(words))
    return "\n".join(lines) + "\n"


def _flips(dem):
    return {frozenset(m.generators[0]): m.probability / 2 for m in dem.to_lines().mechanisms}


def test_equals_stims_model():
    stim = pytest.importorskip("stim")
    compared = refused = 0
    for seed in range(900):
        text = _random_stim_text(stim, random.Random(seed), layers=6 + seed % 12)
        c = from_stim(text)
        try:
            theirs = stim.Circuit(text).detector_error_model()
        except ValueError as error:
            assert "non-deterministic observables" in str(error)
            with pytest.raises(ValueError, match="not deterministic without noise"):
                DetectorErrorModel.from_circuit(c)
            refused += 1
            continue
        dem = DetectorErrorModel.from_circuit(c)
        assert dem.num_observables == theirs.num_observables
        errors = {frozenset(t.val for t in e.targets_copy()): e.args_copy()[0] for e in theirs if e.type == "error"}
        assert _flips(dem) == pytest.approx(errors, rel=1e-9), seed
        compared += bool(errors)
    assert compared > 150 and refused > 80


def test_samples_follow_stims_law():
    stim = pytest.importorskip("stim")
    text = ("OBSERVABLE_INCLUDE(0) X0 X1\nOBSERVABLE_INCLUDE(1) Z0\nDEPOLARIZE2(0.3) 0 1\nM 1\nDETECTOR rec[-1]\n"
            "OBSERVABLE_INCLUDE(1) Z0\nRX 1\nOBSERVABLE_INCLUDE(0) X0\nOBSERVABLE_INCLUDE(2) X1 rec[-1]\n")
    # The X of qubit 1 is lost in M, so observable 0 is random and only the others have a model.
    text = text.replace("OBSERVABLE_INCLUDE(0) X0 X1", "OBSERVABLE_INCLUDE(0) X0")
    c = from_stim(text)
    law = dem_law(DetectorErrorModel.from_circuit(c))
    shots = 300_000
    np.random.seed(2)
    assert chi_square_test(*Program(c).sample_detectors(shots), law).passed
    det, values = stim.Circuit(text).compile_detector_sampler(seed=2).sample(shots, separate_observables=True)
    assert chi_square_test(det.astype(np.int64), values.astype(np.int64), law).passed


def test_text_both_ways():
    stim = pytest.importorskip("stim")
    models = 0
    for seed in range(150):
        text = _random_stim_text(stim, random.Random(seed), layers=8)
        if "MPP" in text or "OBSERVABLE" not in text:
            continue
        c = from_stim(text)
        out = to_stim(c)
        again = from_stim(out)
        assert to_stim(again) == out
        assert stim.Circuit(out).num_observables == stim.Circuit(text).num_observables
        with _backend._without_native():
            assert to_stim(c) == out and str(from_stim(text)) == str(c)
        try:
            dem = DetectorErrorModel.from_circuit(c)
        except ValueError:
            continue
        assert _rows(again) == _rows(c) and len(dem.mechanisms) >= 0
        models += bool(dem.mechanisms)
    assert models > 10


def test_what_from_stim_writes():
    c = from_stim("OBSERVABLE_INCLUDE(2) X0 !Z0 Z1 X1 X1\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    assert [op.params for op in c.operations if op.gate_id == gatedata.OBSERVABLE_PART_ID] == [
        {"index": 2, "pauli": "Y0*Z1", "expr": "0"}, {"index": 0, "expr": "rec[-1]"}, {"index": 1, "expr": "0"},
        {"index": 2, "expr": "0"}]
    # Without a Pauli target nothing changes, and a product that cancels adds nothing.
    assert not has_parts(from_stim("M 0\nOBSERVABLE_INCLUDE(1) rec[-1]\n"))
    c = from_stim("OBSERVABLE_INCLUDE(0) X0 X0\n")
    assert DetectorErrorModel.from_circuit(c).num_observables == 1
    for bad in ("X0*X1", "Q0", "X0^2", "X", "3"):
        with pytest.raises(ValueError, match="line 1: OBSERVABLE_INCLUDE takes records and Paulis"):
            from_stim(f"OBSERVABLE_INCLUDE(0) {bad}\n")


def test_powers_at_odd_q():
    c = from_stim("OBSERVABLE_INCLUDE(0) X0^-1 Y1^2\nOBSERVABLE_INCLUDE(0) X0 X0 Z0\n", dimension=5)
    assert [op.params.get("pauli") for op in c.operations][:2] == ["X0^4*Y1^2", "X0^2*Z0"]
    with pytest.raises(ValueError, match="takes records and Paulis"):
        from_stim("OBSERVABLE_INCLUDE(0) !X0\n", dimension=3)


def test_an_index_for_every_text(monkeypatch):
    text = "R 0\nX_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
    assert DetectorErrorModel.from_circuit(from_stim(text) * 2).num_observables == 2
    monkeypatch.setattr(stim_io, "_INDEX_EVERY_TEXT", True)
    assert DetectorErrorModel.from_circuit(from_stim(text) * 2).num_observables == 1
    assert to_stim(from_stim(text)) == text.replace("rec[-1]", "rec[-1]")
