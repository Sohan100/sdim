"""
Circuits with Paulis controlled by records (FEEDBACK) on the phase space engine
(sdim/_phase_feedback.py).

The reference is the tableau, which has no FEEDBACK.  `deferred` turns each gate into a CNOT or CZ
from a copy of the measured qudit, which has the same law of records, and `tableau_law` follows
every outcome the tableau can draw on that circuit, so its law is exact.  Noisy circuits are
compared with the plain Python law of tests/_phase_space.py.
"""

import itertools
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _phase_shots
from sdim.tableau._draws import private_draws
from tests import _phase_space as reference_law, _statevector
from tests.test_phase_space_engine import chi_squared, counts_of, noise_terms

SMALL = (3, 5, 7)
BIG = (65537, 2147483629)
PAULIS = {"X": "CNOT", "X_INV": "CNOT_INV", "Z": "CZ", "Z_INV": "CZ_INV", "Y": "CY"}


def controlled(c, pauli, record, qudit):
    """FEEDBACK of `pauli` on `qudit` from rec[record]."""
    c.add_gate(PAULIS[pauli], f"rec[{record}]", qudit)


def run(c, shots, seed=0, tableau=None):
    random.seed(seed)
    np.random.seed(seed)
    program = _phase_shots.feedback_program(c, tableau)
    return program, program.sample_measurements(shots, method="phase_space")


def random_feedback_circuit(rng, q, n, gates, measurements, feedbacks, noise=0, two_qudit=True):
    """Clifford gates with measurements, resets, noise and record-controlled Paulis between them."""
    c = Circuit(n, q)
    for a in range(n):
        c.add_gate("H", a)
    c.add_gate("M", rng.randrange(n))
    records = 1
    kinds = ["gate"] * gates + ["measure"] * measurements + ["feedback"] * feedbacks + ["noise"] * noise
    rng.shuffle(kinds)
    for kind in kinds:
        a, b = rng.sample(range(n), 2)
        if kind == "gate":
            name = rng.choice(("H", "H_INV", "P", "P_INV", "X", "Z_INV", "MUL", "CNOT", "CNOT_INV", "CZ", "CZ_INV",
                               "SWAP"))
            if name == "MUL":
                c.add_gate(name, a, a=rng.randrange(1, q))
            elif name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"):
                c.add_gate(name, a, b)
            else:
                c.add_gate(name, a)
        elif kind == "measure":
            name = rng.choice(("M", "M", "M_X", "RESET"))
            c.add_gate(name, a)
            records += name != "RESET"
        elif kind == "noise":
            if two_qudit and rng.random() < 0.3:
                c.add_gate("N2", a, b, prob=0.3)
            else:
                c.add_gate("N1", a, noise_channel=rng.choice("dfp"), prob=0.3)
        else:
            controlled(c, rng.choice(tuple(PAULIS)), -rng.randrange(1, records + 1), a)
    c.add_gate("M", list(range(n)))
    return c


def deferred(c):
    """
    The circuit with each FEEDBACK as a gate from a copy of the measured qudit, on an extra qudit
    that a CNOT fills before the measurement.  Its records have the same law.
    """
    records, used = [], set()
    for op in c.operations:
        if op.name in ("M", "M_X"):
            records.append(op)
        elif op.name == "FEEDBACK":
            k = int(op.params["rec"])
            used.add(k + len(records) if k < 0 else k)
    copy_of = {k: c.num_qudits + i for i, k in enumerate(sorted(used))}
    out = Circuit(c.num_qudits + len(used), c.dimension)
    k = 0
    for op in c.operations:
        a, b, params = op.qudit_index, op.target_index, op.params or {}
        if op.name in ("M", "M_X"):
            if k in copy_of:
                if op.name == "M_X":
                    out.add_gate("H_INV", a)
                out.add_gate("CNOT", a, copy_of[k])
                if op.name == "M_X":
                    out.add_gate("H", a)
            k += 1
            out.add_gate(op.name, a)
        elif op.name == "FEEDBACK":
            record = int(params["rec"])
            control = copy_of[record + k if record < 0 else record]
            # Y^m is X^m Z^m up to a phase of m, which the computational basis control takes.
            gates = {"X": ["CNOT"], "X_INV": ["CNOT_INV"], "Z": ["CZ"], "Z_INV": ["CZ_INV"], "Y": ["CZ", "CNOT"]}
            for name in gates[params["pauli"]]:
                out.add_gate(name, control, a)
        elif b is not None:
            out.add_gate(op.name, a, b, **params)
        else:
            out.add_gate(op.name, a, **params)
    return out


class Chooser:
    """A generator that gives the listed outcomes and then zeros, and keeps what it gave."""

    def __init__(self, prefix):
        self.prefix, self.taken = prefix, []

    def choice(self, options):
        value = self.prefix[len(self.taken)] if len(self.taken) < len(self.prefix) else 0
        self.taken.append(value)
        return value


def tableau_law(c) -> dict:
    """The exact law of the records of a noiseless circuit with FEEDBACK, from the tableau."""
    program = Program(deferred(c))
    q, law, stack = c.dimension, {}, [[]]
    while stack:
        prefix = stack.pop()
        chooser = Chooser(prefix)
        with private_draws(chooser):
            record = tuple(program.sample_measurements(1, method="tableau")[0].tolist())
        program = Program(deferred(c))
        for i in range(len(prefix), len(chooser.taken)):
            stack.extend(chooser.taken[:i] + [v] for v in range(1, q))
        law[record] = law.get(record, 0.0) + q ** -len(chooser.taken)
    return law


def assert_chi_squared(cases, shots):
    """One chi squared over several (records, law) pairs, at five sigma on both sides."""
    statistic, freedom = 0.0, 0
    for records, law in cases:
        s, f = chi_squared(counts_of(records), law, shots)
        statistic += s
        freedom += f
    assert abs(statistic - freedom) < 5 * np.sqrt(2 * freedom) + 1, (statistic, freedom)


@pytest.mark.parametrize("q", SMALL)
def test_exact_law_of_small_circuits(q):
    rng = random.Random(q)
    cases, shots = [], 20000
    for k in range(12):
        c = random_feedback_circuit(rng, q, 2 if q == 7 else 2 + k % 2, 8, 2, 4)
        exact = tableau_law(c)
        # The two references agree exactly, and share no code.
        other = reference_law.record_law(c, noise_terms)
        assert set(exact) == set(other)
        assert all(abs(exact[r] - other[r]) < 1e-9 for r in exact)
        cases.append((run(c, shots, seed=k)[1], exact))
    assert_chi_squared(cases, shots)


def paulis_in_place_of_noise(c):
    """Each (probability, circuit) of a noisy circuit with its noise gates as fixed Paulis."""
    choices = [_statevector._noise_terms(op, c.dimension) if op.name in ("N1", "N2") else None
               for op in c.operations]
    for terms in itertools.product(*[t for t in choices if t is not None]):
        left, p = iter(terms), 1.0
        out = Circuit(c.num_qudits, c.dimension)
        for op, noisy in zip(c.operations, choices):
            a, b, params = op.qudit_index, op.target_index, op.params or {}
            if noisy is not None:
                probability, paulis = next(left)
                p *= probability
                for i, x, z in paulis:
                    for name, count in (("X", x), ("Z", z)):
                        for _ in range(count):
                            out.add_gate(name, (a, b)[i])
            elif op.name == "FEEDBACK":
                controlled(out, params["pauli"], params["rec"], a)
            elif b is not None:
                out.add_gate(op.name, a, b, **params)
            else:
                out.add_gate(op.name, a, **params)
        yield p, out


@pytest.mark.parametrize("q", (3, 5))
def test_exact_law_with_noise_and_feedback(q):
    """Every Pauli of every noise gate, on the tableau, against the engine's noisy shots."""
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("N1", 0, noise_channel="f", prob=0.3)
    c.add_gate("M", 0)
    controlled(c, "X_INV", -1, 1)
    c.add_gate("N1", 1, noise_channel="d", prob=0.2)
    c.add_gate("M_X", 1)
    controlled(c, "Y", -1, 0)
    controlled(c, "Z", -2, 1)
    c.add_gate("H", 1)
    c.add_gate("M", [0, 1])
    law = {}
    for p, noiseless in paulis_in_place_of_noise(c):
        for record, value in tableau_law(noiseless).items():
            law[record] = law.get(record, 0.0) + p * value
    assert abs(sum(law.values()) - 1) < 1e-9
    assert_chi_squared([(run(c, 100000)[1], law)], 100000)


def teleport(q, rng, gates=12, noise=0.0):
    """
    A random one-qudit Clifford state on qudit 0, teleported to qudit 2 through a Bell pair with the
    corrections from the two records, then undone.  The last record is 0.
    """
    c = Circuit(3, q)
    applied = []
    for _ in range(gates):
        name = rng.choice(("H", "P", "X", "Z", "MUL"))
        if name == "MUL":
            scalar = rng.randrange(1, q)
            applied.append(("MUL", {"a": scalar}))
        else:
            applied.append((name, {}))
        c.add_gate(applied[-1][0], 0, **applied[-1][1])
    c.add_gate("H", 1)
    c.add_gate("CNOT", 1, 2)
    c.add_gate("CNOT_INV", 0, 1)
    c.add_gate("M_X", 0)
    c.add_gate("M", 1)
    # CNOT_INV leaves x_1 = x_1 - x_0, and M_X reads the z of qudit 0.
    controlled(c, "X_INV", -1, 2)
    controlled(c, "Z", -2, 2)
    if noise:
        c.add_gate("N1", 2, noise_channel="f", prob=noise)
    for name, params in reversed(applied):
        if name == "MUL":
            c.add_gate("MUL", 2, a=pow(params["a"], -1, q))
        else:
            c.add_gate(name + "_INV", 2)
    c.add_gate("M", 2)
    return c


@pytest.mark.parametrize("q", SMALL + BIG)
def test_teleportation(q):
    rng = random.Random(q % 1000)
    for k in range(6):
        c = teleport(q, rng)
        records = run(c, 2000, seed=k)[1]
        assert not records[:, -1].any()
        assert records[:, :2].max() < q and records.min() >= 0
    if q in SMALL:
        cases = []
        for k in range(4):
            c = teleport(q, rng, noise=0.3)
            cases.append((run(c, 20000, seed=k)[1], reference_law.record_law(c, noise_terms)))
        assert_chi_squared(cases, 20000)


def repeated_correction(q, rounds, noise):
    """
    A qudit in |+> measured, shifted back by its record and measured again, round after round, with
    a second qudit that collects the records.  RESET records sit between the named ones.
    """
    c = Circuit(3, q)
    for r in range(rounds):
        c.add_gate("H", 0)
        c.add_gate("M", 0)
        controlled(c, "X_INV", -1, 0)
        controlled(c, "X", -1, 1)
        if noise:
            c.add_gate("N1", 0, noise_channel="f", prob=noise)
        c.add_gate("M", 0)
        c.add_gate("RESET", 2)
        # Takes the error back off with the record of the second measurement.
        controlled(c, "X_INV", -1, 0)
        c.add_gate("M", 0)
    c.add_gate("M", 1)
    return c


@pytest.mark.parametrize("q", SMALL + BIG)
def test_repeated_correction(q):
    records = run(repeated_correction(q, 30, 0.0), 500)[1]
    per_round = records[:, :-1].reshape(500, 30, 4)
    assert not per_round[:, :, 1:].any()
    assert np.array_equal(records[:, -1], per_round[:, :, 0].sum(axis=1) % q)
    noisy = run(repeated_correction(q, 30, 0.2), 500)[1][:, :-1].reshape(500, 30, 4)
    assert noisy[:, :, 1].any() and not noisy[:, :, 3].any()
    if q in SMALL:
        c = repeated_correction(q, 1 if q == 7 else 2, 0.3)
        assert_chi_squared([(run(c, 40000)[1], reference_law.record_law(c, noise_terms))], 40000)


@pytest.mark.parametrize("q", SMALL)
def test_random_circuits_with_noise_and_feedback(q):
    rng = random.Random(100 + q)
    cases, shots = [], 20000
    for k in range(20):
        c = random_feedback_circuit(rng, q, 3 if q == 3 else 2, 14, 1, 5, noise=2, two_qudit=q == 3)
        cases.append((run(c, shots, seed=k)[1], reference_law.record_law(c, noise_terms)))
    assert_chi_squared(cases, shots)


@pytest.mark.skipif(not _backend.native_available(), reason="needs the C++ extension")
@pytest.mark.parametrize("q", (3, 5, 7, *BIG))
def test_native_and_numba_give_the_same_bytes(q, monkeypatch):
    rng = random.Random(q % 97)
    circuits = [random_feedback_circuit(rng, q, 4, 40, 10, 20, noise=4) for _ in range(5)]
    circuits.append(repeated_correction(q, 20, 0.1))
    for k, c in enumerate(circuits):
        for shots in (1, 100, 600):
            native = run(c, shots, seed=k)[1]
            with _backend._without_native():
                assert run(c, shots, seed=k)[1].tobytes() == native.tobytes()
            for isa in _backend.native_supported_isas():
                monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
                assert run(c, shots, seed=k)[1].tobytes() == native.tobytes(), isa
                monkeypatch.undo()


@pytest.mark.parametrize("q", SMALL + BIG)
def test_the_tableau_after_the_shot(q):
    """The last shot's state is the computational basis state of its last records."""
    rng = random.Random(q % 89)
    for k in range(5):
        c = random_feedback_circuit(rng, q, 3, 20, 4, 8, noise=1)
        program, records = run(c, 3, seed=k)
        final = records[-1, -3:]
        tableau = program.stabilizer_tableau
        again = Circuit(3, q)
        again.add_gate("M", [0, 1, 2])
        assert np.array_equal(Program(again, tableau=tableau).sample_measurements(1, method="tableau")[0], final)
        results = program.measurement_results
        assert [results[a][-1][0].measurement_value for a in range(3)] == final.tolist()


def test_several_circuits_and_initial_tableau():
    """A record of an earlier circuit of the program, from a start other than |0...0>."""
    q = 5
    first = Circuit(2, q)
    first.add_gate("M", 0)
    second = Circuit(2, q)
    second.add_gate("M", 1)
    second.add_gate("CNOT", "rec[-1]", 1)
    second.operations[-1].params["rec"] = -2
    second.add_gate("RESET", 0)
    second.add_gate("CNOT", "rec[-1]", 1)
    second.operations[-1].params["rec"] = 0
    second.add_gate("M", 1)
    start = Circuit(2, q)
    start.add_gate("X", [0, 0, 1])
    basis = Program(start)
    basis.simulate()
    program = _phase_shots.feedback_program(Circuit(2, q), basis.stabilizer_tableau)
    program.circuits = [first, second]
    records = program.sample_measurements(20, method="phase_space")
    assert np.array_equal(records, np.tile([2, 1, 2, (1 + 2 + 2) % q], (20, 1)))


def test_every_other_route_still_refuses():
    c = teleport(3, random.Random(0))
    with pytest.raises(ValueError, match="does not support FEEDBACK"):
        Program(c)
    program = _phase_shots.feedback_program(c)
    for call in (lambda: program.sample_measurements(2),
                 lambda: program.sample_measurements(2, method="tableau"),
                 lambda: program.sample_measurements(2, reference="phase_space"),
                 lambda: program.sample_detectors(2),
                 lambda: program.sample_detectors(2, reference="phase_space"),
                 lambda: program.simulate(shots=2)):
        with pytest.raises(ValueError, match="does not support FEEDBACK"):
            call()
    # And the phase space records after them.
    assert not program.sample_measurements(5, method="phase_space")[:, -1].any()


def test_bad_records_are_refused():
    q = 3
    c = Circuit(1, q)
    c.add_gate("M", 0)
    c.add_gate("CNOT", "rec[-1]", 0)
    for record in (-2, 1):
        c.operations[-1].params["rec"] = record
        with pytest.raises(ValueError, match=r"FEEDBACK refers to rec"):
            _phase_shots.feedback_program(c)
    c.operations[-1].params["rec"] = -1
    program = _phase_shots.feedback_program(c)
    program.sample_measurements(2, method="phase_space")
    # A change after a call is seen.
    c.operations[-1].params["rec"] = 5
    with pytest.raises(ValueError, match=r"FEEDBACK refers to rec"):
        program.sample_measurements(2, method="phase_space")


def test_one_change_after_a_call():
    q = 7
    c = Circuit(1, q)
    c.add_gate("X", 0)
    c.add_gate("M", 0)
    c.add_gate("CNOT", "rec[-1]", 0)
    c.add_gate("M", 0)
    program, records = run(c, 4)
    assert records.tolist() == [[1, 2]] * 4
    c.operations[-2].params["pauli"] = "X_INV"
    assert program.sample_measurements(4, method="phase_space").tolist() == [[1, 0]] * 4
    assert program.measurement_results[0][1][0].measurement_value == 0


def detector_circuit(q, noise):
    """Teleportation and feedback resets with detectors and an observable, all 0 without noise."""
    c = teleport(q, random.Random(q % 101), noise=noise)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    controlled(c, "X_INV", -1, 0)
    if noise:
        c.add_gate("N1", 0, noise_channel="f", prob=noise)
    c.add_gate("RESET", 1)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="2 * rec[-1]")
    c.add_gate("DETECTOR", expr="rec[-1] * rec[-3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] - rec[-3]")
    return c


def detector_law(c, noisy) -> dict:
    """The exact law of (detectors, observables) of `noisy`, from the law of the records of the reference."""
    def m_only(record):
        kinds = [op.name for op in c.operations if op.name in ("M", "M_X", "RESET")]
        return [v for v, kind in zip(record, kinds) if kind != "RESET"]

    q = c.dimension
    reference = m_only(next(iter(reference_law.record_law(c, noise_terms))))
    law = {}
    for record, p in reference_law.record_law(noisy, noise_terms).items():
        rec = [(v - r) % q for v, r in zip(m_only(record), reference)]
        values = (rec[-3] % q, 2 * rec[-1] % q, rec[-1] * rec[-3] % q, (rec[-1] - rec[-3]) % q)
        law[values] = law.get(values, 0.0) + p
    return law


@pytest.mark.parametrize("q", (3, 5))
def test_law_of_detectors(q):
    noiseless, noisy = detector_circuit(q, 0.0), detector_circuit(q, 0.25)
    random.seed(1)
    np.random.seed(1)
    program = _phase_shots.feedback_program(noisy)
    detectors, observables = _phase_shots.sample_detectors(program, 40000)
    values = np.concatenate([detectors, observables], axis=1)
    assert_chi_squared([(values, detector_law(noiseless, noisy))], 40000)


@pytest.mark.parametrize("q", SMALL + BIG)
def test_detectors_without_noise(q):
    program = _phase_shots.feedback_program(detector_circuit(q, 0.0))
    detectors, observables = _phase_shots.sample_detectors(program, 300)
    assert detectors.shape == (300, 3) and observables.shape == (300, 1)
    assert not detectors.any() and not observables.any()
    empty = _phase_shots.sample_detectors(program, 0)
    assert empty[0].shape == (0, 3) and empty[1].shape == (0, 1)


def test_detectors_in_pieces():
    """More shots than a piece gives the rows that the records of one call would."""
    q = 3
    c = detector_circuit(q, 0.3)
    random.seed(5)
    np.random.seed(5)
    detectors, _ = _phase_shots.sample_detectors(_phase_shots.feedback_program(c), 20000)
    random.seed(5)
    np.random.seed(5)
    reference_seed = random.getrandbits(64)
    program = _phase_shots.feedback_program(c)
    cache = _phase_shots._cache(program)
    seed = random.getrandbits(64) ^ int(np.random.randint(0, 2 ** 64, dtype=np.uint64))
    reference = cache.point_plan(False).run(reference_seed, 1)[0]
    records = cache.point_plan(True).run(seed, 20000)[0]
    kinds = [op.name for op in c.operations if op.name in ("M", "M_X", "RESET")]
    shifts = ((records - reference) % q)[:, [k != "RESET" for k in kinds]]
    assert np.array_equal(detectors[:, 0], shifts[:, -3])
