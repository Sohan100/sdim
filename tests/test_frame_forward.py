"""The forward frame sampler (sdim._frame_forward) gives the rows of the plain Python reference of its draws."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from ._frame_reference import Frame
from .test_frame_draws import DIMENSIONS, random_circuit

from sdim import Circuit, _backend
from sdim._frame_forward import ForwardShots, _Kinds, _read_operations, plan_of
from sdim._poisson_plan import MAX_PAIRS

NATIVE = _backend._native() is not None
ISAS = _backend.native_supported_isas()


def rows(plan, seed, first, shots, isa=None, dtype=np.int64, packed=False, threads=None, table=None):
    """The rows from the run through the gates, or from the table of what each noise gate reaches with one kind of sets."""
    assert not table or plan.make_table(table)
    source = ForwardShots(plan, seed, first + shots, isa, from_table=table is not None)
    source.next(first)
    outs = tuple(np.empty((shots, (w + 7) // 8 if packed else w), dtype=dtype) for w in plan.widths)
    source.fill(source.next(shots), outs, packed, threads)
    return outs


def ways(plan):
    """The kinds of tables, and None for the run through the gates."""
    return (None, "places", "bits") if plan.q == 2 and plan.native is not None else (None, "places")


def plans(circuit):
    """The plan of every way to read the circuit and of every kernel."""
    n, q = circuit.num_qudits, circuit.dimension
    if NATIVE:
        # From the arrays of the circuit, which a read of its operations turns into a list.
        kinds = _Kinds(q)
        assert _backend._native().FrameForward(n, q).read(circuit.__dict__["operations"], kinds.store_row,
                                                         kinds.store_factor)
        yield plan_of([circuit], n, q)
    assert circuit.operations
    if NATIVE:
        yield plan_of([circuit], n, q)
    yield plan_of([circuit], n, q, use_native=False)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_every_kernel_gives_the_rows_of_the_reference(q):
    for seed in range(8):
        circuit = random_circuit(q, seed)
        frame = Frame(random_circuit(q, seed))      # one of its own, since it reads the operations
        first, shots = ((0, 1), (0, 65), (63, 2), (100, 64))[seed % 4]
        _, expected = frame.forward(seed, first, shots)
        for plan in plans(circuit):
            assert plan.shots == frame.shots
            for table in ways(plan):
                got = np.concatenate(rows(plan, seed, first, shots, table=table), axis=1)
                # The reference has the detectors first, as the plan does.
                assert got.tolist() == expected


def surface_like(q, qudits, rounds, p=0.01, own_rates=False):
    """
    Rounds of parity checks on a ring with all kinds of noise. Large enough for tiles of 64 shots and several fill blocks.
    With own_rates each location has a probability of its own, between a third of the given one and three times that.
    """
    def noise(name, *qudits, prob, **kwargs):
        if not own_rates:
            return circuit.add_gates(name, *map(list, qudits), prob=prob, **kwargs)
        for location in zip(*qudits):
            circuit.add_gate(name, *location, prob=prob * float(3 ** random.uniform(-1, 1)), **kwargs)

    random = np.random.default_rng(q)
    circuit = Circuit(2 * qudits, q)
    data, ancillas = range(qudits), range(qudits, 2 * qudits)
    for r in range(rounds):
        noise("N1", data, noise_channel="d", prob=p)
        for step in (0, 1):
            targets = [(k + step) % qudits for k in data]
            circuit.add_gates("CNOT" if step == 0 else "CNOT_INV", targets, list(ancillas))
            noise("N2", targets, ancillas, prob=p / 2)
        noise("N1", ancillas, noise_channel="f", prob=p)
        circuit.add_gates("M", list(ancillas))
        circuit.add_gates("RESET", list(ancillas))
        for k in data:
            back = f" - rec[{k - 2 * qudits}]" if r else ""
            circuit.add_gate("DETECTOR", expr=f"rec[{k - qudits}]{back}")
    circuit.add_gates("M", list(data))
    circuit.add_gate("LOGICAL_OBSERVABLE", expr=" + ".join(f"{1 + k % (q - 1)}*rec[{k - qudits}]" for k in data))
    return circuit


@pytest.mark.parametrize("q", (2, 3, 5, 7, 257, 65537, 2147483629))
@pytest.mark.parametrize("own_rates", (False, True))
def test_rows_do_not_depend_on_how_they_are_drawn(q, own_rates, monkeypatch):
    monkeypatch.setattr("sdim._frame_forward._THREAD_NS", 1)       # so that a few shots use several threads
    circuit = surface_like(q, 30, 24, own_rates=own_rates)
    plan = plan_of([circuit], circuit.num_qudits, q)
    assert plan.shots < 1024 and plan.n + plan.records > 1024
    shots = 1100 if NATIVE else 130
    whole = np.concatenate(rows(plan, 5, 0, shots), axis=1)
    assert whole.any(axis=0).mean() > 0.9
    for table in ways(plan):
        for first, count in ((0, 1), (0, 63), (0, 64), (0, 65), (7, 100), (64, 64)):
            assert (np.concatenate(rows(plan, 5, first, count, table=table), axis=1) == whole[first:first + count]).all()
        for isa in ISAS:
            assert (np.concatenate(rows(plan, 5, 0, shots, isa, table=table), axis=1) == whole).all()
        for threads in (1, 3):
            assert (np.concatenate(rows(plan, 5, 3, shots - 3, threads=threads, table=table), axis=1) == whole[3:]).all()
        for dtype in (np.uint8, np.int16, np.int32):
            if q <= np.iinfo(dtype).max:
                assert (np.concatenate(rows(plan, 5, 0, 90, dtype=dtype, table=table), axis=1) == whole[:90]).all()
        if q == 2:
            det, obs = rows(plan, 5, 0, shots, dtype=np.uint8, packed=True,
                            table=table)
            assert (det == np.packbits(whole[:, :-1], axis=1, bitorder="little")).all()
            assert (obs == np.packbits(whole[:, -1:], axis=1, bitorder="little")).all()
    if NATIVE:
        other = plan_of([circuit], circuit.num_qudits, q, use_native=False)
        assert (np.concatenate(rows(other, 5, 60, 70), axis=1) == whole[60:130]).all()


@pytest.mark.parametrize("q", (2, 3))
def test_threads_can_share_a_new_plan(q):
    # A call of many tiles makes tables for the numbers of events that later calls share. Short calls do without them.
    circuit = surface_like(q, 30, 24, own_rates=True)
    shots = [1, 2000, 64, 2000, 3, 1500] if NATIVE else [1, 70, 3]
    whole = np.concatenate(rows(plan_of([circuit], circuit.num_qudits, q), 5, 0, max(shots)), axis=1)
    with ThreadPoolExecutor(len(shots)) as pool:
        for _ in range(20 if NATIVE else 1):
            plan = plan_of([circuit], circuit.num_qudits, q)
            for count, got in zip(shots, pool.map(lambda count, plan=plan: rows(plan, 5, 0, count), shots)):
                assert (np.concatenate(got, axis=1) == whole[:count]).all()


@pytest.mark.parametrize("q", (2, 3))
def test_classes_of_unequal_rates_in_several_blocks(q):
    circuit = surface_like(q, 60, 24, 0.3, own_rates=True)
    other = plan_of([circuit], circuit.num_qudits, q, use_native=False)
    # (form, value words, group, first source, sources, every shot, equal rates, mean)
    assert any(block[3] and not block[6] for block in other.blocks if block[0] < 4)
    plan = plan_of([circuit], circuit.num_qudits, q)
    whole = np.concatenate(rows(other, 5, 0, 130), axis=1)
    for table in ways(plan):
        for isa in ISAS or [None]:
            assert (np.concatenate(rows(plan, 5, 0, 130, isa, table=table), axis=1) == whole).all()


@pytest.mark.parametrize("q", (2, 3, 5))
def test_the_choice_of_the_way_depends_on_the_circuit_and_the_shots(q):
    """A table is for many shots, and not for circuits whose detectors are random without noise."""
    def chosen(circuit, shots, records=False):
        plan = plan_of([circuit], circuit.num_qudits, q, records=records)
        return [ForwardShots(plan, 1, n).from_table for n in shots]

    checks = surface_like(q, 30, 24)
    least = 256 if q == 2 else 64
    assert chosen(checks, (1, least - 1, least, 5000)) == [False, False, True, True]
    assert chosen(checks, (5000, 1, least)) == [True, False, True]        # whatever came before
    assert chosen(checks, (5000,), records=True) == [False]
    for k in range(200):
        checks.add_gate("M_X" if k % 2 else "M", 0)
        checks.add_gate("DETECTOR", expr="rec[-1]")
    assert chosen(checks, (5000,)) == [False]
    plan = plan_of([checks], checks.num_qudits, q)
    first, *others = [np.concatenate(rows(plan, 2, 10, 600, table=table), axis=1) for table in ways(plan)]
    assert all((first == other).all() for other in others) and len(np.unique(first[:, 24 * 30:-1])) == q


@pytest.mark.parametrize("q", (6, 2**30, 2147483646))
def test_nonunit_scale_cancels_only_some_detectors(q):
    """Twice the target's reach survives on the first detector and vanishes on the second."""
    circuit = Circuit(2, q)
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.7)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", 1)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("DETECTOR", expr=f"{q // 2}*rec[-1]")
    plan = plan_of([circuit], 2, q)
    gates = rows(plan, 3, 0, 65)[0]
    assert gates[:, 0].any() and not gates[:, 1].any()
    if plan.native is not None:
        # Two original terms and one surviving term. The space for merging
        # two pairs is temporary and does not count against the table limit.
        assert not plan.native.make_table(2, 0, 16, 0)
        assert plan.native.make_table(3, 0, 16, 0)
    np.testing.assert_array_equal(rows(plan, 3, 0, 65, table="places")[0], gates)


@pytest.mark.parametrize("q", (2, 3))
def test_a_table_that_would_be_too_large_is_left_out(q, monkeypatch):
    monkeypatch.setattr("sdim._frame_forward._TABLE_SIZE", 0)
    # A fault reaches every later detector.
    circuit = Circuit(1, q)
    for _ in range(400):
        circuit.add_gate("N1", 0, noise_channel="d", prob=0.01)
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
    plan = plan_of([circuit], 1, q)
    source = ForwardShots(plan, 0, 1000)
    # At q = 2 the rows have seven words, which are 32 or fewer for each gate. Only the extension has such rows.
    assert source.from_table == (q == 2 and NATIVE) and not plan.make_table("places")
    outs = tuple(np.empty((1000, w), dtype=np.uint8) for w in plan.widths)
    ForwardShots(plan, 0, 1000, from_table=False).fill((0, 1000), outs, False)
    assert (outs[0][:, -1] != 0).mean() > 0.4


@pytest.mark.parametrize("q", (2, 3))
def test_the_end_of_a_stream(q):
    """The last shots have the rows of the reference, and a call past them raises, also for NumPy integers."""
    circuit, frame, want = random_circuit(q, 3), Frame(random_circuit(q, 3)), None
    for plan in plans(circuit):
        limit = min((MAX_PAIRS // max(1, plan.pairs)) * plan.shots, 1 << 63) - 1       # the end of the last call
        if want is None:
            end, want = limit, frame.forward(7, limit - 5, 5)[1]
        assert end == limit
        for table in ways(plan):
            got = rows(plan, 7, end - 5, 5, table=table)
            assert np.hstack(got).tolist() == want
        outs = tuple(np.empty((5, w), dtype=np.int64) for w in plan.widths)
        with pytest.raises(ValueError, match="no more shots"):
            ForwardShots(plan, 7, end + 1)
        with pytest.raises(ValueError, match="no more shots"):
            ForwardShots(plan, 7, np.int64((1 << 63) - 1) if end < (1 << 63) - 1 else np.uint64(1 << 63))
        with pytest.raises(TypeError):
            ForwardShots(plan, 7, 5.0)
        source = ForwardShots(plan, 7, end)
        assert source.next(np.int32(3)) == (0, 3) and type(source.position) is int
        with pytest.raises(TypeError):
            source.next(1.5)
        for first in (end - 4, (1 << 63) - 5, (1 << 63) - 1):
            with pytest.raises(ValueError, match="no more shots"):
                source.fill((np.int64(first), 5), outs, False)
            if plan.native is not None:
                with pytest.raises(ValueError, match="no more shots"):
                    plan.native.sample(*source.key, first, 5, *outs, False, source.isa, False, False)


def test_a_numpy_integer_does_not_wrap_at_the_end_of_a_stream():
    # Each of these gates is a block of its own, and 2^57 tiles times 128 pair numbers are 0 in 64 bits.
    circuit = Circuit(1, 2)
    for _ in range(127):
        circuit.add_gate("N1", 0, noise_channel="d", prob=0.75)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    plan = plan_of([circuit], 1, 2)
    assert plan.pairs == 128 and plan.shots == 64
    with pytest.raises(ValueError, match="no more shots"):
        ForwardShots(plan, 7, np.int64((1 << 63) - 1))


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
def test_arrays_that_cannot_hold_the_rows_are_refused():
    plan = plan_of([random_circuit(2, 3)], 4, 2)
    source = ForwardShots(plan, 7, 5)
    swapped = np.dtype(np.int64).newbyteorder()

    def draw(dtypes, packed=False):
        outs = tuple(np.zeros((5, (w + 7) // 8 if packed else w), dtype=t) for w, t in zip(plan.widths, dtypes))
        source.fill((0, 5), outs, packed)
        return outs
    for dtype in (float, np.float32, complex, bool, swapped, "S1", "m8[s]", [("a", np.int64)]):
        for dtypes in ((dtype, dtype), (np.dtype(f"i{np.dtype(dtype).itemsize}") if np.dtype(dtype).itemsize <= 8 else np.int64, dtype)):
            with pytest.raises((ValueError, BufferError)):
                draw(dtypes)
    with pytest.raises(ValueError, match="wrong shape or type"):
        draw((bool, bool), True)
    outs = [np.frombuffer(bytearray(5 * w * 8 + 1), np.int64, 5 * w, 1).reshape(5, w) for w in plan.widths]
    with pytest.raises(ValueError, match="wrong shape or type"):
        source.fill((0, 5), outs, False)
    expected = [part.tolist() for part in draw((np.int64, np.int64))]
    for code in "bBhHiIlLqQ":
        assert [part.tolist() for part in draw((code, code))] == expected


def noisy_circuit(q, noise, gates=60):
    """Gates with the noise (name, params) in turn, and a detector for each measurement."""
    circuit = Circuit(5, q)
    for i in range(gates):
        name, params = noise[i % len(noise)]
        a, b = i % 5, (i + 1 + i // 5 % 4) % 5
        circuit.add_gate("CNOT", a, b)
        circuit.add_gate(name, a, *([b] if name == "N2" else []), **params)
    for a in range(5):
        circuit.add_gate("M", a)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
    return circuit


@pytest.mark.skipif(not NATIVE, reason="the extension has a plan of its own")
@pytest.mark.parametrize("q", (2, 3, 7, 65537, 2147483629))
def test_the_plan_of_the_extension_is_the_plan_of_python(q):
    """Tiles, blocks, their means and the parts of the candidates that are kept, for one or many rates."""
    rng = np.random.default_rng(q % 1000)
    cases = [[("N1", dict(noise_channel=c, prob=p))] for c in "fpd" for p in (1e-300, 1e-9, 0.001, 0.3)]
    cases += [[("N2", dict(prob=p))] for p in (5e-324, 1e-3, 0.5)]
    for _ in range(40):
        size = 10.0 ** -rng.integers(0, 12)
        noise = []
        for _ in range(rng.integers(1, 9)):
            p = float(rng.random() * size * 0.45)
            channel = "fpd2"[rng.integers(4)]
            noise.append(("N2", dict(prob=p)) if channel == "2" else ("N1", dict(noise_channel=channel, prob=p)))
        cases.append(noise)
    seen, checked = set(), 0
    for noise in cases:
        circuit = noisy_circuit(q, noise, int(rng.integers(1, 200)))
        plan, other = plan_of([circuit], 5, q), plan_of([circuit], 5, q, use_native=False)
        if hasattr(plan, "blocks"):     # a rate of 1/2 or more, which the extension leaves to Python
            assert any(params["prob"] > 0.2 for _, params in noise)
            continue
        checked += 1
        blocks, kinds = plan.native.parts()
        # Python makes one kind of equal parameters, and numbers the kinds and groups in the same order.
        assert [tuple(b) for b in blocks] == [tuple(b) for b in other.blocks]
        assert [tuple(k) for k in kinds] == [(limit, *row) for limit, *row in other.kinds]
        assert (plan.shots, plan.pairs, plan.widths, plan.records) == (other.shots, other.pairs, other.widths, other.records)
        assert (plan.fill_width, plan.per_word) == (other.fill_width, other.per_word)
        assert plan.expected == pytest.approx(other.expected, rel=1e-15)
        seen.add(plan.shots)
    assert len(seen) > 1 and checked > 40


@pytest.mark.parametrize("large", (False, True))
@pytest.mark.parametrize("q", (2, 3, 11, 257, 2147483629))
def test_a_few_shots_anywhere_in_the_stream(q, large):
    """A short piece runs only the words that hold it, and draws only the fills of its shots."""
    circuit = surface_like(q, 30, 6, 0.05) if large else surface_like(q, 5, 4)
    circuit.add_gate("M_X", 0)          # random without noise
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    plan = plan_of([circuit], circuit.num_qudits, q, use_native=NATIVE)
    assert (plan.shots == 64) == large
    whole = np.concatenate(rows(plan, 8, 0, 2100), axis=1)
    assert len(np.unique(whole)) > 1
    for first, count in ((0, 1), (1, 62), (5, 8), (5, 9), (63, 1), (63, 2), (64, 64), (100, 100), (191, 2), (200, 300),
                         (1000, 24), (1000, 25), (1023, 2), (1100, 1), (1300, 700), (2099, 1)):
        part = np.concatenate(rows(plan, 8, first, count), axis=1)
        assert (part == whole[first:first + count]).all(), (first, count)


@pytest.mark.skipif(not NATIVE, reason="compares the extension with the numba twin")
@pytest.mark.parametrize("q", (2, 3, 6, 65537, 2147483629))
def test_the_numba_twin_gives_the_rows_of_the_extension(q):
    """Through the gates and from the table, one or several tiles at a time, dense and packed."""
    for seed, circuit in enumerate((surface_like(q, 12, 5), surface_like(q, 30, 6, 0.05), random_circuit(q, 3))):
        n = circuit.num_qudits
        plan, twin = plan_of([circuit], n, q), plan_of([circuit], n, q, use_native=False)
        assert twin.native is None
        for first, shots in ((0, 1), (70, 3), (500, 1100), (0, 3000)):
            for packed in (False, True)[:1 + (q == 2)]:
                dtype = np.uint8 if packed else np.int64
                expected = rows(plan, seed, first, shots, packed=packed, dtype=dtype)
                for table in ways(twin):
                    got = rows(twin, seed, first, shots, packed=packed, dtype=dtype, table=table)
                    assert all((a == b).all() for a, b in zip(got, expected))


@pytest.mark.parametrize("use_native", (False, True)[:1 + NATIVE])
def test_a_store_is_read_as_the_list_is(use_native):
    """The Python reader leaves a store open, and knows a detector's text by how far it looks back."""
    for q in (2, 3, 5):
        circuit = surface_like(q, 6, 5)
        circuit.add_gate("DETECTOR", expr="rec[0] + rec[-1]")
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[0] + rec[-1]")
        circuit.add_gate("LOGICAL_OBSERVABLE", expr=" rec[ -2 ]  +  rec[-1]")
        listed = surface_like(q, 6, 5)
        listed.operations = list(circuit.operations)
        again = surface_like(q, 6, 5)
        for expr in ("rec[0] + rec[-1]", None, "rec[0] + rec[-1]"):
            again.add_gate(*(("M", 0) if expr is None else ("DETECTOR",)), **({} if expr is None else dict(expr=expr)))
        again.add_gate("LOGICAL_OBSERVABLE", expr=" rec[ -2 ]  +  rec[-1]")
        kinds = _Kinds(q)
        got = _read_operations([again], again.num_qudits, q, kinds, use_native)
        assert not again.__dict__["operations"].closed
        other = _read_operations([listed], listed.num_qudits, q, _Kinds(q), use_native)
        assert all(np.array_equal(a, b) for a, b in zip(got, other)) and len(got) == len(other)


@pytest.mark.skipif(not NATIVE, reason="the loops are those of the extension")
@pytest.mark.parametrize("q", (3, 5, 127, 32749, 65537, 2147483629))
def test_rows_of_every_short_length(q):
    """Short rows have loops of their own for each length and type of value."""
    for detectors in range(11):
        for observables in (0, 1, 9 - min(detectors, 8)):
            circuit = Circuit(2, q)
            for _ in range(detectors + observables):
                circuit.add_gate("N1", 0, noise_channel="d", prob=0.4)
                circuit.add_gate("M", 0)
            for k in range(detectors + observables):
                circuit.add_gate("DETECTOR" if k < detectors else "LOGICAL_OBSERVABLE", expr=f"rec[{-1 - k}]")
            plan = plan_of([circuit], 2, q)
            assert plan.make_table("places")
            for dtype in (np.uint8, np.uint16, np.uint32, np.int64):
                if np.iinfo(dtype).max < q - 1:
                    continue
                for isa in ISAS:
                    found = []
                    for table in (False, True):
                        det, obs = (np.full((70, width), 99, dtype) for width in (detectors, observables))
                        plan.native.sample(3, 5, 64, 70, det, obs, False, isa, table, False)
                        found.append(np.concatenate((det, obs), axis=1))
                    np.testing.assert_array_equal(*found)
                    assert found[0].any() == (detectors + observables > 0)


@pytest.mark.skipif(not NATIVE, reason="the loops are those of the extension")
@pytest.mark.parametrize("noise", ("one", "two", "mixed", "often"))
def test_unequal_pauli_rates_give_the_same_rows_from_a_table(noise):
    """Whole tiles of such gates have a loop of their own at q = 2, and parts of a tile do not."""
    rng = np.random.default_rng(len(noise))
    circuit = Circuit(5, 2)
    scale = 0.6 if noise == "often" else 0.03       # often: one gate fires twice in a shot
    for step in range(60):
        a, b = map(int, rng.permutation(5)[:2])
        circuit.add_gate(("CNOT", "H", "P")[step % 3], a, *([b] if step % 3 == 0 else []))
        w = scale * rng.random(3) if noise != "one" else (0.02, 0.002, 0.001)
        if noise == "two" or step % 2 and noise != "one":
            circuit.add_gate("N2", a, b, pauli_probs={(1, 0, 0, 1): w[0], (0, 1, 1, 0): w[1] / 3, (1, 1, 1, 1): w[2] / 9})
        else:
            circuit.add_gate("N1", a, pauli_probs={(1, 0): w[0] / 3, (0, 1): w[1] / 3, (1, 1): w[2] / 9})
        if noise == "mixed":
            circuit.add_gate("N1", b, noise_channel="d", prob=0.01)
        if step % 4 == 0:
            circuit.add_gate("M", b)
    for k in range(1, 15):
        circuit.add_gate("DETECTOR", expr=f"rec[{-k}] + rec[{-k - 1}]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    plan = plan_of([circuit], 5, 2)
    for table in ("places", "bits"):
        for isa in ISAS:
            for first, shots in ((0, 4096), (1, 3000), (1024, 1025), (77, 20)):
                expected = rows(plan, 9, first, shots, isa)
                for a, b in zip(rows(plan, 9, first, shots, isa, table=table), expected, strict=True):
                    np.testing.assert_array_equal(a, b)
                assert expected[0].any()


@pytest.mark.skipif(not NATIVE, reason="the loops are those of the extension")
@pytest.mark.parametrize("q", (2, 3, 5, 257, 2147483629))
def test_rows_beyond_the_caches_are_those_of_the_gates(q):
    """The table adds its events to long rows in steps that fetch ahead: above 1 MiB for a tile at q = 2, else for a call."""
    qudits, rounds = 100, 1400 if q == 2 else 40
    circuit = Circuit(qudits, q)
    everyone, pairs = list(range(qudits)), (list(range(0, qudits, 2)), list(range(1, qudits, 2)))
    for k in range(rounds):
        circuit.add_gates("RESET", everyone)
        circuit.add_gates("N1", everyone, noise_channel="d" if k % 3 else "f", prob=0.004 * (1 + k % 2))
        circuit.add_gates("CNOT", *pairs)
        circuit.add_gates("N2", *pairs, prob=0.003)
        circuit.add_gates("M", everyone)
        for a in range(0, qudits, 2):
            circuit.add_gate("DETECTOR", expr=f"rec[{a - qudits}]")
            circuit.add_gate("DETECTOR", expr=f"rec[{a - qudits}] - rec[{a + 1 - qudits}]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    plan = plan_of([circuit], qudits, q)
    value = 1 / 8 if q == 2 else 4 if q > 2**16 else 2 if q > 2**8 else 1
    assert plan.widths[0] * (plan.shots if q == 2 else 512) * value > 1 << 20
    dtype = np.uint8 if q <= 256 else np.int64
    for first, shots in (0, 64), (0, 700), (37, 600):
        expected = rows(plan, 5, first, shots, dtype=dtype)
        assert expected[0].any()
        for isa in ISAS:
            for one, other in zip(rows(plan, 5, first, shots, isa, dtype, table="places"), expected):
                np.testing.assert_array_equal(one, other)
