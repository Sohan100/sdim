"""
sdim._m2d, records to detectors: against Stim's converter at q = 2, and against the detectors of
the same shots at every q.  Circuits with Paulis controlled by records are compared with their
deferred form, where each controlling record is copied to a spare qudit and the Pauli is a gate.
"""

import contextlib
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim._feedback_rewrite import FeedbackProgram
from sdim._m2d import compile_m2d_converter
from sdim.stim_io import from_stim

PRIMES = (2, 3, 5, 7, 257, 65537, 2147483629)
FEEDBACK = {"CNOT": "CNOT", "CNOT_INV": "CNOT_INV", "CZ": "CZ", "CZ_INV": "CZ_INV"}


def _random_ops(rng, q, n, length, feedback):
    """(name, args, params) steps of a random noisy circuit; feedback steps name a record."""
    ops, records = [], 0
    one = ["H", "H_INV", "P", "P_INV", "X", "Z", "I"]
    for _ in range(length):
        r = rng.random()
        if r < 0.3:
            ops.append((rng.choice(one), (rng.randrange(n),), {}))
        elif r < 0.45 and n > 1:
            ops.append((rng.choice(["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]), tuple(rng.sample(range(n), 2)), {}))
        elif r < 0.65:
            ops.append((rng.choice(["M", "M", "M_X"]), (rng.randrange(n),), {}))
            records += 1
        elif r < 0.72:
            ops.append(("RESET", (rng.randrange(n),), {}))
        elif r < 0.8:
            ops.append(("N1", (rng.randrange(n),), {"prob": 0.3, "noise_channel": rng.choice("dfp")}))
        elif r < 0.83 and n > 1:
            ops.append(("N2", tuple(rng.sample(range(n), 2)), {"prob": 0.3}))
        elif feedback and records:
            ops.append(("feedback", (rng.choice(list(FEEDBACK)), rng.randrange(records), rng.randrange(n)), {}))
    if not records:
        ops.append(("M", (0,), {}))
    return ops


def _circuit(ops, q, n):
    """The circuit of the steps, with its feedback as FEEDBACK gates."""
    circuit = Circuit(n, q)
    for name, args, params in ops:
        if name == "feedback":
            gate, record, qudit = args
            circuit.add_gate(gate, f"rec[{record}]", qudit)
        else:
            circuit.add_gate(name, *args, **params)
    return circuit


def _deferred(ops, q, n):
    """
    The same circuit without feedback: spare qudit n + k keeps a copy of record k, and the Pauli of
    rec[k] is that gate from the spare.  M_X measures another basis, so its copy is made there.
    """
    used = sorted({args[1] for name, args, _ in ops if name == "feedback"})
    spare = {record: n + i for i, record in enumerate(used)}
    circuit = Circuit(n + len(used), q)
    record = 0
    for name, args, params in ops:
        if name == "feedback":
            gate, k, qudit = args
            circuit.add_gate(gate, spare[k], qudit)
            continue
        if name in ("M", "M_X") and record in spare:
            if name == "M_X":
                circuit.add_gate("H_INV", args[0])
            circuit.add_gate("CNOT", args[0], spare[record])
            if name == "M_X":
                circuit.add_gate("H", args[0])
        circuit.add_gate(name, *args, **params)
        record += name in ("M", "M_X")
    return circuit


def _null_space(rows, q):
    """A basis of the v with rows @ v = 0 mod the prime q."""
    matrix = [[int(x) % q for x in row] for row in rows]
    columns = len(matrix[0])
    pivots, rank = [], 0
    for c in range(columns):
        pivot = next((r for r in range(rank, len(matrix)) if matrix[r][c]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        inverse = pow(matrix[rank][c], -1, q)
        matrix[rank] = [x * inverse % q for x in matrix[rank]]
        for r in range(len(matrix)):
            if r != rank and matrix[r][c]:
                f = matrix[r][c]
                matrix[r] = [(x - f * y) % q for x, y in zip(matrix[r], matrix[rank])]
        pivots.append(c)
        rank += 1
    basis = []
    for free in sorted(set(range(columns)) - set(pivots)):
        v = [0] * columns
        v[free] = 1
        for r, c in enumerate(pivots):
            v[c] = -matrix[r][free] % q
        basis.append(v)
    return basis


def _record_columns(circuit):
    """The columns of sample_measurements that are records: M and M_X, not RESET."""
    gates = [op.gate_id for op in circuit.operations if op.gate_id in (14, 15, 16)]
    return [i for i, gate in enumerate(gates) if gate != 16]


def _deterministic_detectors(rng, circuit, q):
    """Expressions that are constant on the noiseless outcomes of `circuit` (without feedback)."""
    noiseless = Circuit(circuit.num_qudits, q)
    for op in circuit.operations:
        if op.name not in ("N1", "N2"):
            noiseless.add_gate(op.name, op.qudit_index, op.target_index)
    keep = _record_columns(circuit)
    samples = Program(noiseless).sample_measurements(3 * len(keep) + 40)[:, keep]
    basis = _null_space((samples - samples[0]) % q, q) if keep else []
    expressions = []
    for v in basis:
        other = rng.choice(basis)
        factor = rng.randrange(q) if rng.random() < 0.5 else 0
        v = [(x + factor * y) % q for x, y in zip(v, other)]
        terms = [f"{c}*rec[{k}]" if c != 1 else f"rec[{k}]" for k, c in enumerate(v) if c]
        constant = rng.choice([0, 0, 1, q - 1])
        expressions.append(" + ".join(terms + ([str(constant)] if constant else [])) or "0")
    if len(expressions) > 1:
        # Not linear, and the same for every reference sample.
        expressions.append(f"({expressions[0]}) * ({expressions[1]})")
    return expressions


def _add_detectors(circuit, expressions, observables):
    for i, expression in enumerate(expressions):
        circuit.add_gate("LOGICAL_OBSERVABLE" if i in observables else "DETECTOR", expr=expression)


def _check(seed, q, feedback):
    rng = random.Random(seed)
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    n = rng.randint(1, 4)
    ops = _random_ops(rng, q, n, rng.randint(1, 30), feedback)
    sampled = _deferred(ops, q, n) if feedback else _circuit(ops, q, n)
    expressions = _deterministic_detectors(rng, sampled, q)
    observables = {i for i in range(len(expressions)) if rng.random() < 0.2}
    target = _circuit(ops, q, n)
    _add_detectors(sampled, expressions, observables)
    _add_detectors(target, expressions, observables)
    shots = rng.choice([0, 1, 31, 32, 33, 63, 64, 65, 200, 513])
    state, np_state = random.getstate(), np.random.get_state()
    records = Program(sampled).sample_measurements(shots)
    random.setstate(state)
    np.random.set_state(np_state)
    detectors, logicals = Program(sampled).sample_detectors(shots)
    converter = compile_m2d_converter(target)
    if feedback:
        # The ancillas are never measured, so the columns are the records and the resets.
        assert records.shape[1] == converter.num_measurements + converter.num_resets
    got = converter.convert(records, reset_columns=True)
    np.testing.assert_array_equal(got[0], detectors)
    np.testing.assert_array_equal(got[1], logicals)
    keep = _record_columns(sampled)
    with _backend._without_native():
        plain = converter.convert(records[:, keep].astype("uint32"))
    np.testing.assert_array_equal(plain[0], detectors)
    np.testing.assert_array_equal(plain[1], logicals)
    return detectors.size + logicals.size


@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("q", PRIMES)
def test_detectors_of_the_same_shots(q, feedback):
    values = sum(_check(1000 * q + seed, q, feedback) for seed in range(60))
    assert values > 1000


def _stim_circuit(rng):
    n = rng.randint(1, 6)
    lines, records = [], 0
    one = ["H", "S", "S_DAG", "X", "Y", "Z", "SQRT_X", "SQRT_Y", "H_YZ", "C_XYZ", "I"]
    for _ in range(rng.randint(1, 40)):
        r = rng.random()
        if r < .25:
            lines.append(f"{rng.choice(one)} {rng.randrange(n)}")
        elif r < .40 and n > 1:
            a, b = rng.sample(range(n), 2)
            lines.append(f"{rng.choice(['CX', 'CY', 'CZ', 'SWAP', 'ISWAP', 'SQRT_XX'])} {a} {b}")
        elif r < .60:
            bang = "!" if rng.random() < .25 else ""
            lines.append(f"{rng.choice(['M', 'MX', 'MY', 'MR', 'MRX', 'MRY'])} {bang}{rng.randrange(n)}")
            records += 1
        elif r < .66:
            lines.append(f"{rng.choice(['R', 'RX', 'RY'])} {rng.randrange(n)}")
        elif r < .70 and n > 1:
            a, b = rng.sample(range(n), 2)
            lines.append(f"MPP {rng.choice('XYZ')}{a}*{rng.choice('XYZ')}{b}")
            records += 1
        elif r < .82 and records:
            lines.append(f"{rng.choice(['CX', 'CY', 'CZ'])} rec[-{rng.randint(1, records)}] {rng.randrange(n)}")
    return "\n".join(lines) or "M 0"


@pytest.mark.parametrize("batch", range(8))
def test_against_stim(batch):
    stim = pytest.importorskip("stim")
    compared = 0
    for seed in range(batch * 50, batch * 50 + 50):
        rng = random.Random(seed)
        circuit = stim.Circuit(_stim_circuit(rng))
        records = circuit.num_measurements
        if not records:
            continue
        # Detectors that are deterministic: parities that noiseless samples never change.
        samples = circuit.compile_sampler(seed=seed).sample(200).astype(np.uint8)
        for v in _null_space(samples ^ samples[0], 2):
            name = rng.choice(["DETECTOR", "OBSERVABLE_INCLUDE(1)"])
            circuit += stim.Circuit(name + "".join(f" rec[{k - records}]" for k, c in enumerate(v) if c))
        shots = rng.choice([0, 1, 63, 64, 65, 513, 600])
        data = np.random.default_rng(seed).integers(0, 2, (shots, records)).astype(bool)
        skip = rng.random() < 0.2
        theirs = circuit.compile_m2d_converter(skip_reference_sample=skip).convert(
            measurements=data, separate_observables=True)
        ours = compile_m2d_converter(from_stim(str(circuit), 2), skip_reference_sample=skip)
        got = ours.convert(data, dtype=np.uint8)
        np.testing.assert_array_equal(got[0], theirs[0])
        np.testing.assert_array_equal(got[1], theirs[1])
        packed = np.packbits(data, axis=1, bitorder="little")
        got = ours.convert(packed, input_bit_packed=True, bit_packed=True, append_observables=True)
        expected = np.concatenate(theirs, axis=1)
        np.testing.assert_array_equal(got, np.packbits(expected, axis=1, bitorder="little"))
        compared += expected.size
    assert compared > 1000


def _wide_circuit(q, records, detectors, observables):
    circuit = Circuit(1, q)
    for _ in range(records):
        circuit.add_gate("M", 0)
    rng = random.Random(records * 1000 + detectors)
    for i in range(detectors + observables):
        terms = [f"{rng.choice([1, q - 1, rng.randrange(1, q)])}*rec[{k}]"
                 for k in rng.sample(range(records), min(records, rng.randrange(4)))]
        expression = " + ".join(terms + [str(rng.randrange(q))])
        circuit.add_gate("DETECTOR" if i < detectors else "LOGICAL_OBSERVABLE", expr=expression)
    return circuit


@pytest.mark.parametrize("q", [2, 3, 2147483629])
@pytest.mark.parametrize("width", [0, 1, 63, 64, 65, 129])
def test_edges_native_and_numpy_give_the_same_bytes(q, width):
    records = max(width, 1)
    circuit = _wide_circuit(q, records, width, width % 7)
    converter = compile_m2d_converter(circuit, skip_reference_sample=True)
    rng = np.random.default_rng(width)
    values = [[*(op.params["expr"].split(" + ")), op.gate_id] for op in circuit.operations if op.gate_id in (19, 20)]
    for shots in (0, 1, 63, 64, 65, 511, 512, 513):
        data = rng.integers(0, q, (shots, records))
        expected = np.array([[sum(eval(t, {"rec": row}) for t in v[:-1]) % q for v in values]
                             for row in data.tolist()], dtype=np.int64).reshape(shots, len(values))
        kinds = [(dtype, False, False) for dtype in (np.int64, np.uint32)]
        if q == 2:
            kinds += [(np.uint8, False, False), (bool, False, False), (np.int16, False, True),
                      (np.uint8, True, False), (np.uint8, True, True)]
        for dtype, packed_in, packed_out in kinds:
            given = data.astype(dtype)
            if packed_in:
                given = np.packbits(given, axis=1, bitorder="little")
                if records % 8 and shots:
                    given[:, -1] |= np.uint8(255 << (records % 8) & 255)       # padding bits are not read
            results = []
            for native in (True, False):
                with contextlib.nullcontext() if native else _backend._without_native():
                    results.append(converter.convert(given, input_bit_packed=packed_in, bit_packed=packed_out,
                                                     dtype="auto"))
            whole = (expected[:, :width], expected[:, width:])
            for a, b, part in zip(*results, whole):
                assert a.tobytes() == b.tobytes() and a.shape == b.shape and a.dtype == b.dtype
                if packed_out:
                    part = np.packbits(part.astype(np.uint8), axis=1, bitorder="little")
                np.testing.assert_array_equal(a, part)


@pytest.mark.parametrize("native", [True, False])
def test_input_is_checked(native):
    with contextlib.nullcontext() if native else _backend._without_native():
        for q in (2, 5):
            converter = compile_m2d_converter(_wide_circuit(q, 70, 3, 0), skip_reference_sample=True)
            data = np.zeros((600, 70), dtype=np.int64)
            data[530, 69] = q
            data[531, 0] = -1
            with pytest.raises(ValueError, match=rf"measurements\[530, 69\] is {q}, which is not a residue mod {q}"):
                converter.convert(data)
            data[530, 2] = -3
            with pytest.raises(ValueError, match=r"measurements\[530, 2\] is -3"):
                converter.convert(data)
            with pytest.raises(ValueError, match=r"shape \(shots, 70\), not \(3, 69\)"):
                converter.convert(np.zeros((3, 69), dtype=np.uint8))
            with pytest.raises(ValueError, match="shape"):
                converter.convert(np.zeros(70, dtype=np.uint8))
            with pytest.raises(ValueError, match="integer or bool"):
                converter.convert(np.zeros((1, 70)))
        with pytest.raises(ValueError, match="bit_packed=True needs qubits"):
            converter.convert(np.zeros((1, 70), dtype=np.uint8), bit_packed=True)
        two = compile_m2d_converter(_wide_circuit(2, 70, 3, 0), skip_reference_sample=True)
        with pytest.raises(ValueError, match="must be uint8"):
            two.convert(np.zeros((1, 9), dtype=np.int8), input_bit_packed=True)


@pytest.mark.parametrize("native", [True, False])
def test_reference_sample(native):
    with contextlib.nullcontext() if native else _backend._without_native():
        for q in (2, 3, 7):
            circuit = Circuit(3, q)
            circuit.add_gate("X", 0)
            circuit.add_gate("H", 1)
            circuit.add_gate("M", [0, 1])
            circuit.add_gate("CNOT", "rec[-2]", 2)
            circuit.add_gate("RESET", 0)
            circuit.add_gate("M", [2, 0])
            circuit.add_gate("DETECTOR", expr="rec[0] - rec[2]")
            circuit.add_gate("DETECTOR", expr="rec[3] + 1")
            converter = compile_m2d_converter(circuit)
            assert converter.reference_sample.tolist() == [1, 0, 1, 0]
            assert (converter.num_measurements, converter.num_resets) == (4, 1)
            detectors, _ = converter.convert([[1, 0, 1, 0], [1, 1, 0, 1]])
            assert detectors.tolist() == [[0, 1], [1, 2 % q]]
            raw, _ = compile_m2d_converter(circuit, skip_reference_sample=True).convert([[1, 0, 1, 0]])
            assert raw.tolist() == [[0, 1]]


def test_programs_and_refusals():
    start = Circuit(2, 3)
    start.add_gate("X", 1)
    program = Program(start)
    program.simulate()
    second = Circuit(2, 3)
    second.add_gate("M", 1)
    second.add_gate("DETECTOR", expr="rec[-1]")
    program = Program(start, tableau=program.stabilizer_tableau)
    program.append_circuit(second)
    converter = compile_m2d_converter(program)
    assert converter.reference_sample.tolist() == [2]              # X applied to |1>
    assert program.measurement_results == []
    magic = Circuit(1, 3)
    magic.add_gate("T", 0)
    magic.add_gate("M", 0)
    magic.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match="skip_reference_sample"):
        compile_m2d_converter(magic)
    assert compile_m2d_converter(magic, skip_reference_sample=True).convert([[2]])[0].tolist() == [[2]]
    missing = Circuit(1, 3)
    missing.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match="rec"):
        compile_m2d_converter(missing)
    early = Circuit(1, 3)
    early.add_gate("CNOT", "rec[-1]", 0)
    with pytest.raises(ValueError, match="FEEDBACK refers to rec"):
        compile_m2d_converter(early)
    with pytest.raises(TypeError, match="Circuit or a Program"):
        compile_m2d_converter("M 0")


@pytest.mark.parametrize("q", [2, 5, 2147483629])
def test_sweep_table_adds_its_product(q):
    """The place a sweep-controlled gate fills in: (table times its matrix) mod q on top of the outputs."""
    circuit = Circuit(3, q)
    circuit.add_gate("M", [0, 1, 2])
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("DETECTOR", expr="rec[-2] + rec[-3]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    converter = compile_m2d_converter(circuit)
    rng = np.random.default_rng(0)
    records = rng.integers(0, q, (7, 3))
    plain = converter.convert(records, append_observables=True)
    nothing = np.zeros((7, 0), dtype=np.uint8)
    np.testing.assert_array_equal(converter.convert(records, sweep_bits=nothing, append_observables=True), plain)
    with pytest.raises(ValueError, match="0 sweep bits"):
        converter.convert(records, sweep_bits=np.zeros((7, 1), dtype=np.uint8))

    matrix = rng.integers(0, q, (4, 3))
    converter._sweep_matrix = matrix
    table = rng.integers(0, q, (7, 4))
    expected = (plain.astype(object) + table.astype(object) @ matrix.astype(object)) % q
    got = converter.convert(records, sweep_bits=table, append_observables=True)
    np.testing.assert_array_equal(got, expected.astype(np.int64))
    detectors, observables = converter.convert(records, sweep_bits=table)
    np.testing.assert_array_equal(np.concatenate((detectors, observables), axis=1), got)
    with pytest.raises(ValueError, match="not a residue"):
        converter.convert(records, sweep_bits=np.full((7, 4), q))
    if q == 2:
        packed = converter.convert(np.packbits(records.astype(np.uint8), axis=1, bitorder="little"),
                                   sweep_bits=np.packbits(table.astype(np.uint8), axis=1, bitorder="little"),
                                   input_bit_packed=True, bit_packed=True, append_observables=True)
        np.testing.assert_array_equal(packed, np.packbits(got.astype(np.uint8), axis=1, bitorder="little"))


@pytest.mark.parametrize("q", [4, 6, 9])
def test_composite_dimension(q):
    """Composite q runs gate by gate: the detectors of records are those of sample_detectors."""
    circuit = Circuit(3, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    circuit.add_gate("RESET", 0)
    circuit.add_gate("X", 2)
    circuit.add_gate("N1", [0, 2], prob=0.4)
    circuit.add_gate("M", [0, 2])
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    circuit.add_gate("DETECTOR", expr="rec[-1] - 1")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="2*rec[-1] + rec[-3] - rec[-4]")
    converter = compile_m2d_converter(circuit)
    assert converter.dimension == q and converter.num_measurements == 4
    shots = 300
    random.seed(q)
    np.random.seed(q)
    detectors, observables = Program(circuit).sample_detectors(shots)
    random.seed(q)
    np.random.seed(q)
    records = Program(circuit).sample_measurements(shots)[:, _record_columns(circuit)]
    ours, logicals = converter.convert(records)
    # The first detector compares two records of one Bell pair: zero on every shot, whatever the draws.
    assert not ours[:, 0].any() and not detectors[:, 0].any()
    # The samples are separate runs, so compare the law of the noisy ones by their definition.
    shifts = (records - converter.reference_sample) % q
    np.testing.assert_array_equal(ours[:, 0], (shifts[:, 1] - shifts[:, 0]) % q)
    np.testing.assert_array_equal(ours[:, 1], shifts[:, 2])
    np.testing.assert_array_equal(ours[:, 2], (shifts[:, 3] - 1) % q)
    np.testing.assert_array_equal(logicals[:, 0], (2 * shifts[:, 3] + shifts[:, 1] - shifts[:, 0]) % q)
    assert (ours[:, 1] != 0).any() and observables.shape == logicals.shape


@pytest.mark.parametrize("q", [4, 6, 9])
def test_composite_reference_takes_zero_for_every_random_outcome(q):
    """M_X of |0> is uniform: the reference is 0 by definition, in every converter."""
    circuit = Circuit(2, q)
    circuit.add_gate("M_X", 0)
    circuit.add_gate("RESET", 0)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", 0)
    circuit.add_gate("X", 1)
    circuit.add_gate("M", 1)
    for record in range(3):
        circuit.add_gate("DETECTOR", expr=f"rec[{record}]")
    records = np.array([[0, 0, 1], [q - 1, 2, 0]])
    for _ in range(20):
        converter = compile_m2d_converter(circuit)
        np.testing.assert_array_equal(converter.reference_sample, [0, 0, 1])
        detectors, _ = converter.convert(records)
        np.testing.assert_array_equal(detectors, [[0, 0, 0], [q - 1, 2, q - 1]])


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("q", [2, 3])
def test_reference_sample_after_resets(q, native):
    """What every noiseless shot of the frame sampler shares holds in the reference sample: fixed records and differences."""
    steps = [("H", (0,), {}), ("RESET", (0,), {}), ("X", (1,), {}), ("RESET", (1,), {}), ("M", (0,), {}),
             ("M", (1,), {}), ("X", (2,), {}), ("M", (2,), {}), ("feedback", ("CNOT", 2, 0), {}), ("M", (0,), {}),
             ("RESET", (0,), {}), ("M", (0,), {})]
    circuits = [_circuit(steps, q, 3)]
    for seed in range(60):
        ops = [op for op in _random_ops(random.Random(seed), q, 3, 30, True) if op[0] not in ("N1", "N2")]
        circuits.append(_circuit(ops + [("RESET", (0,), {}), ("M", (0,), {}), ("M", (1,), {})], q, 3))
    compared = 0
    with contextlib.nullcontext() if native else _backend._without_native():
        for circuit in circuits:
            converter = compile_m2d_converter(circuit)
            rows = FeedbackProgram(circuit).sample_measurements(80)[:, converter._record_columns]
            reference = converter.reference_sample
            for differences, value in ((rows, reference), *(((rows - rows[:, [k]]) % q, (reference - reference[k]) % q)
                                                            for k in range(rows.shape[1]))):
                fixed = (differences == differences[0]).all(axis=0)
                assert np.array_equal(value[fixed], differences[0][fixed])
                compared += int(np.count_nonzero(differences[0][fixed]))
        assert compile_m2d_converter(circuits[0]).reference_sample.tolist() == [0, 0, 1, 1, 0]
    assert compared > 100
