"""The state engine of `sdim._magic_state`: exact laws of small circuits against the dense simulator."""

import collections
import itertools
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import _magic_state as engine
from sdim.magic import MagicCircuitError, model

from . import _statevector as dense

ONE = ["H", "H_INV", "P", "P_INV", "X", "Z", "T", "T_INV"]
TWO = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP", "CS"]
WEIGHTS = {"H": 3, "H_INV": 1, "P": 1.5, "P_INV": 1, "X": 0.4, "Z": 0.4, "T": 3, "T_INV": 1, "CNOT": 2, "CNOT_INV": 0.5,
           "CZ": 1, "CZ_INV": 0.5, "SWAP": 0.4, "CS": 0.1, "MUL": 0.4, "M": 0.8, "M_X": 0.4, "RESET": 0.5, "FEEDBACK": 0.5}


def _random_circuit(rng, q: int, n: int, gates: int, names=tuple(WEIGHTS), measured: int = 3) -> Circuit:
    """T gates that need not commute, resets, records in the middle, feedback, and random outputs."""
    circuit, records, used = Circuit(n, q), 0, 0
    weights = np.array([WEIGHTS[name] for name in names])
    for a in range(n):
        circuit.add_gate("H", a)
    for name in rng.choice(names, size=gates, p=weights / weights.sum()).tolist():
        a = int(rng.integers(n))
        if name in TWO:
            if n > 1:
                circuit.add_gate(name, a, int((a + rng.integers(1, n)) % n))
        elif name == "MUL":
            circuit.add_gate(name, a, a=int(rng.integers(1, q)))
        elif name in ("M", "M_X", "RESET"):
            if used < measured:
                used += 1
                records += name != "RESET"
                circuit.add_gate(name, a)
        elif name == "FEEDBACK":
            if records:
                circuit.add_gate(name, a, rec=-int(rng.integers(1, records + 1)), pauli=str(rng.choice(["X", "Z", "Y"])))
        else:
            circuit.add_gate(name, a)
    for a in range(n):
        circuit.add_gate("M", a)
    records += n
    circuit.add_gate("DETECTOR", expr=f"rec[{records - 1}]")
    for name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
        reads = rng.integers(q, size=records)
        reads[rng.integers(records)] = 1
        circuit.add_gate(name, expr=" + ".join(f"{c} * rec[{r}]" for r, c in enumerate(reads.tolist()) if c))
    return circuit


def _plans(circuit, faults, tries: int = 2):
    """The plan of the circuit as written, the one with fewer rotations, and the one for quiet faults with its rows."""
    normal = engine.normal_form(circuit, faults)
    quiet, rows = engine.simplify(normal, quiet=True)
    return [engine.make_plan(x, tries) for x in (normal, engine.simplify(normal)[0], quiet)], rows


def _check(circuit, faults, plans, rows, times) -> bool:
    """Compares the laws with one multiple of each fault, and says whether the quiet plan was compared as well."""
    q = circuit.dimension
    forced = [dense.Fault(after, a, x * t % q, z * t % q) for (after, a, x, z), t in zip(faults, times) if t]
    want = dense.detector_law(circuit, forced, reference="zero")
    quiet = not (rows @ np.array(times) % q).any()
    for plan in plans[: 2 + quiet]:
        np.testing.assert_allclose(engine.law(plan, times), want, atol=1e-10)
    return quiet


@pytest.mark.parametrize("q,n,gates,count", [(2, 2, 30, 25), (2, 3, 50, 40), (2, 4, 60, 12), (3, 2, 40, 30), (3, 3, 40, 8),
                                             (5, 1, 26, 20), (5, 2, 22, 15), (7, 1, 16, 12), (11, 1, 24, 6)])
def test_the_law_equals_the_dense_one(q, n, gates, count):
    rng = np.random.default_rng(1000 * q + n)
    widths, quiet = set(), 0
    for _ in range(count):
        circuit = _random_circuit(rng, q, n, gates)
        faults = [(int(rng.integers(-1, len(circuit.operations))), int(rng.integers(n)), *rng.integers(q, size=2).tolist())
                  for _ in range(3)]
        plans, rows = _plans(circuit, faults)
        widths.add(plans[0].width)
        assert plans[2].width <= plans[1].width
        for times in ([0, 0, 0], [1, 0, 0], [1, 1, 0], rng.integers(q, size=3).tolist()):
            quiet += _check(circuit, faults, plans, rows, times)
    assert max(widths) >= min(n, 2) and quiet


@pytest.mark.parametrize("q,n,gates,seed", [(2, 2, 24, 0), (2, 3, 24, 1), (3, 2, 20, 2), (3, 2, 20, 3), (5, 1, 14, 4)])
def test_every_single_fault(q, n, gates, seed):
    # A unit X and a unit Z on every qudit after every instruction.
    rng = np.random.default_rng(seed)
    width = 0
    while width < min(n, 2):
        circuit = _random_circuit(rng, q, n, gates)
        faults = [(after, a, x, 1 - x) for after in range(-1, len(circuit.operations)) for a in range(n) for x in (0, 1)]
        plans, rows = _plans(circuit, faults)
        width = plans[1].width
    for k in range(len(faults)):
        times = [0] * len(faults)
        times[k] = 1
        _check(circuit, faults, plans, rows, times)


@pytest.mark.parametrize("q,least", [(2, 2), (3, 3), (5, 2), (7, 2)])
def test_faults_that_part_several_merged_gates_at_once(q, least):
    # Runs of T gates about two axes with a fault in each gap. Every set of values of the rows is compared.
    circuit = Circuit(1 if q > 5 else 2, q)
    faults = []
    for a in range(circuit.num_qudits):
        circuit.add_gate("H", a)
    for name in ("T", "T", "T_INV") if q == 3 else ("T", "T"):
        for a in range(circuit.num_qudits):
            circuit.add_gate(name, a)
            faults.append((len(circuit.operations) - 1, a, 1, 0))
    if q > 5:
        circuit.add_gate("T", 0)
        faults[1:] = [(len(circuit.operations) - 2, 0, 1, 0)]
    if circuit.num_qudits == 2:
        circuit.add_gate("CZ", 0, 1)
    for a in range(circuit.num_qudits):
        circuit.add_gate("H", a)
        circuit.add_gate("M", a)
        circuit.add_gate("DETECTOR" if a == 0 else "LOGICAL_OBSERVABLE", expr="rec[-1]")
    normal = engine.normal_form(circuit, faults)
    plan = engine.make_plan(engine.simplify(normal)[0], 2)
    merged, rows = engine.simplify(normal, quiet=True)
    quiet_plan = engine.make_plan(merged, 2)
    assert len(rows) >= least
    seen, apart = set(), 0
    for times in itertools.product(range(q), repeat=len(faults)):
        values = tuple((rows @ np.array(times) % q).tolist())
        if values in seen:
            continue
        seen.add(values)
        forced = [dense.Fault(after, a, t, 0) for (after, a, _, _), t in zip(faults, times) if t]
        want = dense.detector_law(circuit, forced, reference="zero")
        np.testing.assert_allclose(engine.law(plan, times), want, atol=1e-10)
        if any(values):
            # The merged gates would give another law for some of these, so the rows are needed.
            apart += not np.allclose(engine.law(quiet_plan, times), want, atol=1e-6)
        else:
            np.testing.assert_allclose(engine.law(quiet_plan, times), want, atol=1e-10)
    assert len(seen) == q ** len(rows) and max(np.count_nonzero(v) for v in seen) == len(rows) and apart


@pytest.mark.parametrize("q,places,seed", [(2, 3, 0), (2, 3, 1), (3, 2, 2)])
def test_every_set_of_faults_at_a_few_places(q, places, seed):
    # All Paulis at each place at the same time, on two qudits.
    rng = np.random.default_rng(seed)
    circuit = _random_circuit(rng, q, 2, 16)
    where = [(int(rng.integers(len(circuit.operations))), int(rng.integers(2))) for _ in range(places)]
    faults = [(*place, x, 1 - x) for place in where for x in (0, 1)]
    plans, rows = _plans(circuit, faults)
    for times in itertools.product(range(q), repeat=2 * places):
        _check(circuit, faults, plans, rows, times)


def test_a_rotation_by_any_angle_at_two(monkeypatch):
    # The T gates of the circuit stand for diag(1, exp(i theta)) in both programs.
    rng = np.random.default_rng(9)
    names = [name for name in WEIGHTS if name not in ("T_INV", "CS")]
    for theta in (0.02, 1.1, np.pi / 2, np.pi):
        monkeypatch.setattr(dense, "t_matrix", lambda d, theta=theta: np.diag([1, np.exp(1j * theta)]))
        for _ in range(8):
            circuit = _random_circuit(rng, 2, 3, 30, names)
            angles = {i: theta for i, op in enumerate(circuit.operations) if op.name == "T"}
            normal = engine.normal_form(circuit, angles=angles)
            want = dense.detector_law(circuit, reference="zero")
            for x in (normal, engine.simplify(normal)[0]):
                np.testing.assert_allclose(engine.law(engine.make_plan(x, 2)), want, atol=1e-10)
            if theta > 1.2:
                assert not len(engine.simplify(normal)[0].axes), "a Clifford rotation is left"


@pytest.mark.parametrize("q", [2, 3, 7, 65537, 2147483629])
def test_a_fault_is_a_pauli_gate_at_its_place(q):
    # The digits of a fault against the phases of the circuit with the Pauli written into it.
    rng = np.random.default_rng(q % 997)
    for _ in range(6):
        circuit = _random_circuit(rng, q, 3, 40)
        after, a = int(rng.integers(len(circuit.operations))), int(rng.integers(3))
        x, z = rng.integers(q, size=2).tolist()
        normal = engine.normal_form(circuit, [(after, a, x, z)])
        written = Circuit(3, q)
        for i, op in enumerate(circuit.operations):
            written.operations.append(op)
            if i == after:
                # X^x and Z^z from one X and one Z each, with multipliers around them.
                for name, power in (("X", x), ("Z", z)):
                    if power:
                        inverse = pow(power, -1, q)
                        first, last = (inverse, power) if name == "X" else (power, inverse)
                        written.add_gate("MUL", a, a=first)
                        written.add_gate(name, a)
                        written.add_gate("MUL", a, a=last)
        other = engine.normal_form(written)
        for before, faulty, digits in ((normal.axes, other.axes, normal.axis_faults),
                                       (normal.outputs, other.outputs, normal.output_faults)):
            assert (before[:, :-1] == faulty[:, :-1]).all()
            assert ((before[:, -1] + digits[:, 0] * (2 if q == 2 else 1) - faulty[:, -1]) % (4 if q == 2 else q) == 0).all()


@pytest.mark.parametrize("q", [2, 3, 7, 65537, 2147483629])
def test_clifford_circuits_at_every_dimension(q):
    # Without T gates nothing is open. The outputs of the tableau simulator lie in the coset of the plan.
    rng = np.random.default_rng(q % 991)
    names = [name for name in WEIGHTS if name not in ("T", "T_INV", "CS", "FEEDBACK")]
    for _ in range(6):
        circuit = _random_circuit(rng, q, 4, 50, names)
        plan = engine.make_plan(engine.normal_form(circuit))
        assert plan.width == 0 and not plan.steps
        reads = dense.detectors(circuit)
        coins = plan.outputs[:, 1:1 + plan.num_coins]
        checks = engine._order._kernel(coins.T, q)
        # A reset has a column too, which is no record.
        kept = [op.name != "RESET" for op in circuit.operations if op.name in ("M", "M_X", "RESET")]
        for records in Program(circuit).sample_measurements(3)[:, kept].tolist():
            raw = np.array([f(records) for f in reads[0] + reads[1]])
            gap = (raw - plan.outputs[:, 0]) % q
            assert not engine._order._dot(checks, gap[:, None], q).any()


def test_a_state_too_large_is_refused_before_it_is_made():
    for q, limit, width in ((2147483629, 1 << 30, 1), (65537, 1 << 20, 1), (3, engine._BYTES * 9 - 1, 2)):
        circuit = Circuit(2, q)
        for a in (0, 1):
            circuit.add_gate("H", a)
            circuit.add_gate("T", a)
        circuit.add_gate("CNOT", 0, 1)
        for a in (0, 1):
            circuit.add_gate("T", a)
            circuit.add_gate("H", a)
        for a in (0, 1):
            circuit.add_gate("M", a)
            circuit.add_gate("DETECTOR", expr="rec[-1]")
        normal = engine.normal_form(circuit)
        with pytest.raises(MagicCircuitError, match=f"STATE_TOO_LARGE.*{limit}") as error:
            engine.make_plan(normal, limit=limit)
        assert f"{engine._BYTES * q**width} bytes" in str(error.value) or width == 1
        assert circuit.operations[error.value.gates[0]].name == "T"
    assert engine.make_plan(normal, limit=engine._BYTES * 9).width == 2


def test_the_vector_at_a_large_dimension_keeps_its_norm():
    # One open qudit at q = 65537: the weights of its measurement, against the sum they come from.
    q = 65537
    circuit = Circuit(1, q)
    for name in ("H", "T", "H_INV", "M"):
        circuit.add_gate(name, 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    plan = engine.make_plan(engine.normal_form(circuit))
    first, last = plan.steps
    assert plan.width == 1 and first.grow and first.x == (1,)
    # T |+> read in the X basis has the amplitudes sum_k w^(k^3 / 6 - k m) / q.
    k = np.arange(q)
    cubes = np.array([pow(int(v), 3, q) * pow(6, -1, q) % q for v in k])
    want = abs(np.fft.fft(np.exp(2j * np.pi * cubes / q)) / q) ** 2
    assert np.isclose(want.sum(), 1)
    f = np.exp(2j * np.pi * engine.turns(plan.normal.phases[first.index], q))
    np.testing.assert_allclose(abs(np.fft.fft(f) / q) ** 2, want, atol=1e-12)


class WindowsNumPy:
    """NumPy before 2 as on Windows, where np.arange gives 32-bit integers."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def arange(*args, dtype=np.int32):
        return np.arange(*args, dtype=dtype)


def test_paulis_at_a_large_dimension_with_32_bit_ranges(monkeypatch):
    q, z = 65537, 65536
    psi = np.ones(q, dtype=complex)
    want = np.exp(-2j * np.pi * np.arange(q, dtype=np.int64) / q)      # Z^-1
    monkeypatch.setattr(engine, "np", WindowsNumPy())
    np.testing.assert_allclose(engine._apply(psi, (0,), (z,), q), want, atol=1e-9)


# Noisy circuits that undo themselves, with T gates about products of Paulis and correlated noise between them.
def _mirrored(seed: int):
    rng = random.Random(seed)
    n = rng.choice([2, 3, 4])
    undo = {"T": "T_INV", "TPP": "TPP_INV", "H": "H_INV", "P": "P_INV", "CNOT": "CNOT_INV", "CZ": "CZ_INV", "CS": "CS_INV"}

    def gate():
        name = rng.choice(["T", "T", "TPP", "TPP", "H", "P", "CNOT", "CZ", "CS"])
        if name == "TPP":
            qudits = rng.sample(range(n), rng.randint(1, n))
            return name, ("*".join(rng.choice("XYZ") + str(a) for a in qudits),)
        return name, tuple(rng.sample(range(n), 2 if name in ("CNOT", "CZ", "CS") else 1))

    def noise():
        qudits = rng.sample(range(n), rng.choice([1, 2]))
        paulis = {tuple(rng.randrange(2) for _ in range(2 * len(qudits))) for _ in range(rng.randint(2, 6))}
        table = {pauli: rng.choice([0.02, 0.05, 0.1]) for pauli in sorted(paulis) if any(pauli)}
        table[(0,) * (2 * len(qudits))] = 1 - sum(table.values())
        return "NOISE", (qudits, table)

    body = [gate() for _ in range(rng.randint(2, 5))]
    ops = [("H", (a,)) for a in range(n)]
    for op in body:
        ops += [op, noise()] if rng.random() < 0.6 else [op]
    ops.append(noise())
    for name, args in reversed(body):
        ops.append((undo[name], args))
        if rng.random() < 0.5:
            ops.append(noise())
    ops += [("M_X", (a,)) for a in range(n)]

    quiet, noisy, tables = Circuit(n, 2), Circuit(n, 2), []
    for name, args in ops:
        if name == "NOISE":
            qudits, table = args
            tables.append((len(quiet.operations) - 1, qudits, table))
            noisy.add_gate(f"N{len(qudits)}", *qudits, pauli_probs={k: p for k, p in table.items() if any(k)})
        else:
            quiet.add_gate(name, *args)
            noisy.add_gate(name, *args)
    for circuit in (quiet, noisy):
        for a in range(n):
            circuit.add_gate("LOGICAL_OBSERVABLE" if a == n - 1 else "DETECTOR", expr=f"rec[{a}]")
    return quiet, noisy, tables


def _density_law(quiet, tables) -> np.ndarray:
    """The law of the records, which are all at the end, from the density matrix."""
    n = quiet.num_qudits
    rho = dense.Sim(2, 2 * n)
    noise = collections.defaultdict(list)
    for after, qudits, table in tables:
        noise[after].append((qudits, table))
    for i, step in enumerate(dense._steps(quiet, (), False)):
        kind, *args = step
        if kind == "MX":
            args = args + [dense.gate_matrix("H_INV", 2)]
        *where, u = args
        where = list(where[0]) if kind == "UK" else where
        rho.many(u, where)
        rho.many(u.conj(), [a + n for a in where])
        for qudits, table in noise[i]:
            total = 0
            for pauli, p in table.items():
                part = dense.Sim(2, 2 * n, rho.psi)
                for k, a in enumerate(qudits):
                    m = dense.pauli_matrix(2, *pauli[2 * k:2 * k + 2])
                    part.one(m, a)
                    part.one(m.conj(), a + n)
                total = total + p * part.psi
            rho.psi = total
    return np.einsum("aa->a", rho.psi.reshape(2**n, 2**n)).real.reshape((2,) * n)


def _noisy_law(plan, tables) -> np.ndarray:
    """The law with noise: the distribution of the digits, times the law for each set of digits."""
    normal, m = plan.normal, len(plan.normal.axes)
    rows = np.vstack([normal.axis_faults, normal.output_faults])
    digits, at = {bytes(8 * len(rows)): 1.0}, 0
    for _, qudits, table in tables:
        width = 2 * len(qudits)
        new = collections.defaultdict(float)
        for pauli, p in table.items():
            move = rows[:, at:at + width] @ np.array(pauli) % 2
            for key, weight in digits.items():
                new[(np.frombuffer(key, dtype=np.int64) ^ move).tobytes()] += weight * p
        digits, at = new, at + width
    laws, total = {}, 0
    for key, weight in digits.items():
        row = np.frombuffer(key, dtype=np.int64)
        if key[:8 * m] not in laws:
            alone = normal._replace(axis_faults=row[:m, None], output_faults=np.zeros((len(row) - m, 1), dtype=np.int64))
            laws[key[:8 * m]] = engine.law(plan._replace(normal=alone), [1])
        total = total + weight * laws[key[:8 * m]][np.ix_(*[[s, 1 - s] for s in row[m:].tolist()])]
    return total


def test_circuits_with_faults_between_merged_gates():
    refused = 0
    for seed in range(60):
        quiet, noisy, tables = _mirrored(seed)
        try:
            model(noisy)
            continue
        except MagicCircuitError as error:
            assert error.code == "FAULT_BETWEEN_MERGED_GATES"
        refused += 1
        faults = [(after, a, x, 1 - x) for after, qudits, _ in tables for a in qudits for x in (1, 0)]
        normal = engine.normal_form(quiet, faults)
        plan = engine.make_plan(engine.simplify(normal)[0], 2)
        np.testing.assert_allclose(_noisy_law(plan, tables), _density_law(quiet, tables), atol=1e-10)
        # Shots whose faults keep the merged gates together need no state.
        merged, rows = engine.simplify(normal, quiet=True)
        assert not len(merged.axes) and len(rows)
    assert refused > 10


@pytest.mark.parametrize("q", [2, 3])
def test_shots_do_not_depend_on_each_other(q):
    # A shot alone gives the same outputs as among others that share its vectors, and the frequencies fit the law.
    rng = np.random.default_rng(q)
    for _ in range(4):
        circuit = _random_circuit(rng, q, 3, 40)
        faults = [(int(rng.integers(len(circuit.operations))), int(rng.integers(3)), 1, 1)]
        plan = engine.make_plan(engine.simplify(engine.normal_form(circuit, faults))[0], 2)
        shots = 20000
        times = np.repeat([0, 1], [shots, 500])[:, None]
        u = rng.random((len(times), plan.num_coins + plan.num_outcomes))
        found = engine.sample(plan, times, u)
        some = rng.permutation(len(times))[:200]
        assert (engine.sample(plan, times[some], u[some]) == found[some]).all()
        for k in some[:20]:
            assert (engine.sample(plan, times[[k]], u[[k]]) == found[k]).all()
        want = engine.law(plan, [0]).ravel()
        counts = np.bincount(np.ravel_multi_index(found[:shots].T, (q,) * 3), minlength=q**3)
        assert not counts[want < 1e-12].any()
        kept = want > 1e-12
        gap = (counts[kept] - shots * want[kept]) / np.sqrt(shots * want[kept] * np.maximum(1 - want[kept], 1e-12))
        assert np.abs(gap).max() < 5


def test_an_outcome_of_rounding_size_is_never_drawn():
    u = np.array([0.0, 1e-18, 0.5, 1 - 2.0**-53])
    assert engine.draw([1e-17, 1.0], u).tolist() == [1, 1, 1, 1]
    assert engine.draw([1.0, 1e-17], u).tolist() == [0, 0, 0, 0]
    assert engine.draw([0.5, 1e-20, 0.5], u).tolist() == [0, 0, 2, 2]


@pytest.mark.parametrize("q", [2, 3, 5, 7, 11])
def test_the_angles_about_a_power_of_an_axis(q):
    # P = w^t A^c has the eigenvalue w^(c k + t) where A has w^k.
    rng = np.random.default_rng(q)
    k = np.arange(q)
    for c in range(1, q):
        for t in range(q):
            row = rng.random(q) if q <= 3 else rng.integers(q, size=3)
            gap = engine.turns(engine._shifted(row, c, t, q), q) - engine.turns(row, q)[(c * k + t) % q]
            gap -= gap[0]
            np.testing.assert_allclose(gap - np.rint(gap), 0, atol=1e-12)
