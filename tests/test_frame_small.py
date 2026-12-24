"""Calls of the forward frame sampler for a few shots (native/src/frame_small.cpp) against its reference and the longer way."""

import gc
import os
import random
import subprocess
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from ._frame_reference import Frame
from .test_frame_draws import random_circuit
from .test_frame_forward import surface_like
from .test_frame_forward_program import outcomes, seeded

from sdim import Circuit, Program, _backend, _frame_forward

DIMENSIONS = (2, 3, 5, 7, 65537, 2147483629)
NATIVE = _backend._native() is not None
native_only = pytest.mark.skipif(not NATIVE, reason="needs the extension")
# The calls take their 64 bits from np.random.get_bit_generator, and sdim goes the longer way without it.
GENERATOR = hasattr(np.random, "get_bit_generator")
needs_generator = pytest.mark.skipif(not GENERATOR, reason="needs np.random.get_bit_generator, which NumPy has from 1.24 on")


@pytest.fixture(autouse=True)
def frame_events(monkeypatch):
    monkeypatch.setenv("SDIM_FRAME_EVENTS", "1")
    monkeypatch.delenv("SDIM_FRAME_CHAIN", raising=False)


@pytest.fixture
def calls(monkeypatch):
    """Counts the calls that the extension answers from a new circuit (`first`) and from a plan (`again`)."""
    made = _frame_forward._small_calls()
    counts = {"first": 0, "again": 0}

    class Counted:
        def first(self, *args):
            found = made.first(*args)
            counts["first"] += type(found) is tuple
            return found

        def again(self, *args):
            counts["again"] += 1
            return made.again(*args)

    monkeypatch.setattr(_frame_forward, "_small_calls", lambda: Counted() if made is not None else None)
    return counts


def plain_circuit(q, seed, rounds=4, distance=5, least=0.02):
    """A repetition code with noise that the extension reads by itself, and with texts of its own for each seed."""
    rng = random.Random(seed)
    circuit = Circuit(2 * distance - 1, q)
    data, checks = list(range(0, 2 * distance - 1, 2)), list(range(1, 2 * distance - 1, 2))
    n = len(checks)
    circuit.add_gates("RESET", data + checks)
    for t in range(rounds):
        circuit.add_gates("N1", data, prob=least + 0.01 * rng.randrange(8), noise_channel="d")
        circuit.add_gates("CNOT", [c - 1 for c in checks], checks)
        circuit.add_gates("CNOT_INV" if rng.randrange(2) else "CNOT", [c + 1 for c in checks], checks)
        circuit.add_gates("N1", checks, prob=rng.choice((0.1, 1e-4, 0.15)), noise_channel=rng.choice("fdp"))
        circuit.add_gates("M", checks)
        circuit.add_gates("RESET", checks)
        for i in range(n):
            a, b = rng.randrange(1, q), rng.randrange(1, q)
            circuit.add_gate("DETECTOR", expr=f"{a}*rec[{i - n}]" + (f" - {b}*rec[-{2 * n - i}]" if t else ""))
    circuit.add_gates("M", data)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr=" + ".join(f"rec[-{k + 1}]" for k in range(distance)))
    return circuit


def call(circuit, seed, shots, **options):
    seeded(seed)
    return Program(circuit).sample_detectors(shots, **options)


def longer_way(circuit, seed, shots, **options):
    """The rows of `sdim._frame_forward.frame_sampler`."""
    seeded(seed)
    parts = list(Program(circuit).iter_detectors(shots, chunk_size=shots, **options))
    assert len(parts) == 1
    return parts[0]


def same(got, want):
    return all(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes() for a, b in zip(got, want, strict=True))


@pytest.mark.parametrize("q", DIMENSIONS)
def test_the_rows_are_those_of_the_reference(q):
    for seed in range(4):
        # Strong noise, since the reference takes seconds for the fills of the longer tiles that weak noise gives.
        for make in (lambda q, seed: plain_circuit(q, seed, least=0.18), random_circuit):
            number, _ = seeded(seed)
            _, want = Frame(make(q, seed)).forward(number, 0, 70)
            for shots in (1, 2, 8, 9, 63, 64, 65, 70):
                program = Program(make(q, seed))
                for _ in range(2):      # from the circuit, then from the plan
                    seeded(seed)
                    assert np.concatenate(program.sample_detectors(shots), axis=1).tolist() == want[:shots]


@pytest.mark.parametrize("q", DIMENSIONS)
def test_every_type_and_packed_rows_are_those_of_the_longer_way(q):
    kinds = [{"dtype": t} for t in ("auto", np.uint8, np.uint16, np.uint32, np.int32, np.int64, np.uint64)
             if t == "auto" or np.iinfo(t).max >= q - 1]
    if q == 2:
        kinds.append({"bit_packed": True})
    for seed, shots in ((0, 1), (1, 3), (2, 8), (3, 9), (4, 200), (5, 512)):
        for options in kinds:
            want = longer_way(plain_circuit(q, seed), seed, shots, **options)
            program = Program(plain_circuit(q, seed))
            for _ in range(2):
                seeded(seed)
                assert same(program.sample_detectors(shots, **options), want)


@native_only
@pytest.mark.parametrize("q", DIMENSIONS)
def test_a_new_circuit_takes_one_call(q, calls):
    program = Program(plain_circuit(q, 0))
    program.sample_detectors(1)
    assert calls == {"first": int(GENERATOR), "again": 0}
    program.sample_detectors(40)
    assert calls == {"first": int(GENERATOR), "again": int(GENERATOR)}
    program.circuits[0].add_gate("DETECTOR", expr="rec[-1]")
    before = program.sample_detectors(1)[0].shape[1]
    assert before == 4 * 4 + 1 and calls["first"] == 2 * GENERATOR


@native_only
@pytest.mark.parametrize("q", DIMENSIONS)
def test_the_rows_without_a_bit_generator_to_ask_for(q, monkeypatch):
    """NumPy before 1.24 has no get_bit_generator."""
    want = [call(plain_circuit(q, 7), 7, shots) for shots in (1, 9, 512)]
    monkeypatch.setattr(_frame_forward, "_bit_generator", None)
    monkeypatch.setattr(_frame_forward, "_made_calls", (None, None))
    assert _frame_forward._small_calls() is None
    for shots, rows in zip((1, 9, 512), want, strict=True):
        assert same(call(plain_circuit(q, 7), 7, shots), rows)


def test_outputs_above_the_size_of_the_pool():
    for options in ({"dtype": np.int64}, {"dtype": np.uint8}, {"bit_packed": True}):
        want = longer_way(surface_like(2, 40, 20), 3, 512, **options)
        program = Program(surface_like(2, 40, 20))
        for _ in range(2):
            seeded(3)
            got = program.sample_detectors(512, **options)
            assert same(got, want) and all(a.flags.writeable and a.flags.c_contiguous for a in got)


def test_other_instruction_sets_give_the_same_rows(monkeypatch):
    want = {q: longer_way(plain_circuit(q, 7), 7, 9) for q in DIMENSIONS}
    for isa in _backend.native_supported_isas():
        monkeypatch.setattr(_frame_forward, "_made_calls", (None, None))
        monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
        for q in DIMENSIONS:
            assert same(call(plain_circuit(q, 7), 7, 9), want[q])
    monkeypatch.undo()
    _frame_forward._made_calls = None, None


def test_texts_of_earlier_circuits_do_not_leak_into_the_next():
    """The reader keeps what it read of a text, and the same text means other things at another place or for another q."""
    texts = ["rec[0] + rec[-1]", "rec[-1]", "2*rec[-1] + rec[-2]", "4*rec[-1]", "rec[-2] - rec[-1]",
             "rec[-1]" + " + rec[-2]" * 9, "rec[-1]" + " " * 90, "rec[-1] + rec[-2] + rec[-3] + rec[-4] + rec[-5]"]
    rng = random.Random(5)
    for step in range(40):
        q = rng.choice((2, 3, 5, 7))
        ops = [("M", rng.randrange(3)) for _ in range(rng.randrange(5, 9))]
        ops += [("DETECTOR", rng.choice(texts)) if rng.randrange(3) else ("M", rng.randrange(3)) for _ in range(30)]
        ops.append(("DETECTOR", "rec[-1]"))

        def make(q=q, ops=ops):
            circuit = Circuit(3, q)
            circuit.add_gates("N1", [0, 1, 2], prob=0.5, noise_channel="d")
            for name, of in ops:
                circuit.add_gate(name, **({"expr": of} if name == "DETECTOR" else {"control": of}))
            return circuit

        number, _ = seeded(step)
        _, want = Frame(make()).forward(number, 0, 5)
        assert np.concatenate(call(make(), step, 5), axis=1).tolist() == want


def test_a_text_that_counts_too_far_back_fails_after_one_that_does_not():
    def make(records):
        circuit = Circuit(2, 3)
        circuit.add_gates("M", [0] * records)
        circuit.add_gate("DETECTOR", expr="rec[-3]")
        return circuit

    assert call(make(3), 0, 1)[0].shape == (1, 1)
    errors = []
    for way in (call, longer_way):
        with pytest.raises(Exception) as error:
            way(make(2), 0, 1)
        errors.append((type(error.value), str(error.value)))
    assert errors[0] == errors[1]


def odd_circuits():
    for q in (2, 3):
        listed = plain_circuit(q, 1)
        assert listed.operations                        # a list from here on
        yield listed
        yield Circuit(2, q)                             # without a gate
        no_noise = Circuit(2, q)
        no_noise.add_gates("M", [0, 1])
        no_noise.add_gate("DETECTOR", expr="rec[-1]")
        yield no_noise
        table = plain_circuit(q, 1)
        table.add_gate("N1", 0, noise_channel="d", prob=0.7)
        table.add_gate("N2", 0, 2, prob=0.7)
        table.add_gates("M", [0, 2])
        table.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
        yield table
        nonlinear = plain_circuit(q, 1)
        nonlinear.add_gate("DETECTOR", expr="rec[-1] * rec[-2]")
        yield nonlinear


def test_other_circuits_give_the_rows_of_the_longer_way():
    for (a, b) in zip(odd_circuits(), odd_circuits(), strict=True):
        assert same(call(a, 2, 6, dtype=np.int64), longer_way(b, 2, 6, dtype=np.int64))


def test_the_state_of_the_program_and_of_both_generators():
    for shots in (1, 300):
        states = []
        for way in (call, longer_way):
            seeded(8)
            circuit = plain_circuit(3, 8)
            program = Program(circuit)
            rows = program.sample_detectors(shots) if way is call else next(program.iter_detectors(shots, chunk_size=shots))
            key, position = np.random.get_state()[1:3]
            states.append((np.concatenate(rows, axis=1).tolist(), outcomes(program), random.getstate(), key.tolist(), position,
                           program.stabilizer_tableau.x_block.tolist(), len(circuit.operations)))
        assert states[0] == states[1]


def test_a_program_has_the_fields_of_one_made_step_by_step():
    class Derived(Program):
        pass

    for q in (2, 3, 6):
        short, steps = Program(Circuit(3, q)).__dict__, Derived(Circuit(3, q)).__dict__
        assert set(short) == set(steps)
        for name, value in steps.items():
            assert type(short[name]) is type(value)
            if value is None or type(value) in (bool, list) and name != "circuits":
                assert short[name] == value
        assert (short["initial_tableau"] is short["_stabilizer_tableau"]) == (steps["initial_tableau"] is steps["_stabilizer_tableau"])


def test_a_t_gate_is_refused_as_before(monkeypatch):
    messages = []
    for on in ("1", "0"):
        monkeypatch.setenv("SDIM_FRAME_EVENTS", on)
        circuit = Circuit(2, 3)
        circuit.add_gate("H", 0)
        circuit.add_gate("T", 1)
        with pytest.raises(Exception) as error:
            Program(circuit)
        messages.append((type(error.value), str(error.value)))
        good = Circuit(2, 3)
        good.add_gate("M", 0)
        good.add_gate("DETECTOR", expr="rec[-1]")
        program = Program(good)
        good.add_gate("T", 0)
        with pytest.raises(Exception) as error:
            program.sample_detectors(1)
        messages.append((type(error.value), str(error.value)))
    assert messages[:2] == messages[2:]


@native_only
def test_the_order_of_the_parameters_of_a_noise_gate_does_not_matter(calls):
    rows = []
    for order in (1, -1):
        circuit = Circuit(2, 3)
        circuit.add_gates("N1", [0, 1], **dict([("noise_channel", "f"), ("prob", 0.3)][::order]))
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        rows.append(call(circuit, 5, 60))
    assert same(*rows) and rows[0][0].any() and calls["first"] == 2 * GENERATOR


@native_only
def test_a_kept_count_is_the_count_without_its_table():
    native = _backend._native()
    rng = random.Random(3)
    means = [1e-300, 1e-13, 1e-3, 0.25, 0.999999, 1.0, 1.5, 7.0, 63.99, 700.2, 4095.9, 4096.0, 4096.5, 9000.0, 65536.0, 0.0, -1.0,
             70000.0, float("nan"), float("inf")]
    means += [rng.random() * 10.0 ** rng.randrange(-4, 4) for _ in range(30)]      # more than a thread keeps
    top = (1 << 64) - 1
    for _ in range(2):
        for mean in means:
            words = [0, 1, top, top - 1] + [rng.randrange(1 << 64) for _ in range(300)]
            words += [min(top, max(0, (1 << rng.randrange(64)) * rng.choice((1, 3)) + rng.randrange(-2, 3))) for _ in range(60)]
            # The steps of the count, to the last word on either side.
            for _ in range(4):
                low, high = sorted(rng.randrange(1 << 64) for _ in range(2))
                at_low = native.poisson_quick_count(mean, low)
                while high - low > 1:
                    middle = (low + high) // 2
                    if native.poisson_quick_count(mean, middle) == at_low:
                        low = middle
                    else:
                        high = middle
                words += [low, high]
            assert [native.kept_count(mean, w) for w in words] == [native.poisson_quick_count(mean, w) for w in words]


@native_only
@needs_generator
def test_arguments_that_cannot_be():
    calls = _frame_forward._small_calls()
    circuit = plain_circuit(2, 0)
    program = Program(circuit)
    program.sample_detectors(1)
    plan = program.__dict__["_forward_plan"][1].native
    byte = np.dtype(np.uint8)
    empty = _backend._native().FrameForward(3, 2)
    for args, error in (((plan, 0, byte, False, False), ValueError), ((plan, -1, byte, False, False), ValueError),
                        ((None, 1, byte, False, False), TypeError), ((empty, 1, byte, False, False), ValueError),
                        ((plan, 1, np.dtype("S3"), False, False), ValueError), ((plan, 1, byte, False, True), ValueError)):
        with pytest.raises(error):
            calls.again(*args)
    odd = Program(plain_circuit(3, 0))
    odd.sample_detectors(1)
    with pytest.raises(ValueError):
        calls.again(odd.__dict__["_forward_plan"][1].native, 1, byte, True, False)


@native_only
def test_nothing_is_left_behind():
    """Neither the store, its readers and its lock, nor references to shared objects."""
    circuit = plain_circuit(2, 0)
    store = circuit.__dict__["operations"]
    for _ in range(3):
        Program(circuit).sample_detectors(1)
    assert store.readers == 0 and not store.closed
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(lambda: store.lock.acquire(blocking=False) and (store.lock.release() or True)).result()
    byte = np.dtype(np.uint8)
    watched = (byte, store, circuit, _frame_forward._small_facts(2)[-1], np.random.mtrand._rand)
    gc.collect()
    before = [sys.getrefcount(x) for x in watched]
    for _ in range(300):
        Program(circuit).sample_detectors(1, dtype=byte)
    gc.collect()
    assert all(abs(sys.getrefcount(x) - b) < 20 for x, b in zip(watched, before, strict=True))
    alive = weakref.ref(circuit)
    del circuit, store, watched
    gc.collect()
    assert alive() is None


@native_only
@needs_generator
def test_nothing_is_left_behind_after_an_error():
    byte = np.dtype(np.uint8)

    def bad(*_):
        raise KeyError("rate")

    calls = _backend._native().SmallCalls("scalar", bad, bad, 256, 1, 1, np.random.get_bit_generator, np.empty)
    circuit = plain_circuit(2, 0)
    circuit.add_gate("N1", 0, noise_channel="d", prob=0.012345678)      # a rate that nobody has asked for yet
    store = circuit.__dict__["operations"]
    store._packed()
    state = np.random.get_state()[2]
    with pytest.raises(KeyError):
        calls.first(store, circuit.num_qudits, 2, 51, 1, _frame_forward._small_facts(2)[-1], 1, byte, False)
    assert store.readers == 0 and np.random.get_state()[2] == state
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(lambda: store.lock.acquire(blocking=False) and (store.lock.release() or True)).result()


def test_threads_with_circuits_of_their_own_and_one_shared():
    """The rows come from one global generator, so only their shapes and, without noise, their values are known."""
    shared = Program(plain_circuit(2, 0))
    start = threading.Barrier(8)

    def run(k):
        start.wait()
        for i in range(40):
            circuit = plain_circuit(2 + k % 2, 100 * k + i, rounds=2)
            det, obs = Program(circuit).sample_detectors(1 + i)
            assert det.shape == (1 + i, 8) and obs.shape == (1 + i, 1) and det.max() < 2 + k % 2
            det, obs = shared.sample_detectors(1 + i)
            assert det.shape == (1 + i, 16) and obs.shape == (1 + i, 1) and max(det.max(), obs.max()) < 2
            quiet = Circuit(2, 3)
            quiet.add_gate("X", 0)
            quiet.add_gates("M", [0, 1])
            quiet.add_gate("DETECTOR", expr="rec[-1]")
            assert not Program(quiet).sample_detectors(3)[0].any()
        return True

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(run, range(8)))


@needs_generator
def test_another_bit_generator_of_numpy():
    """np.random.seed and set_bit_generator decide where a call takes its 64 bits from."""
    before = np.random.get_bit_generator()
    try:
        want = []
        for _ in range(2):
            np.random.set_bit_generator(np.random.PCG64(4))
            random.seed(1)
            want.append(Program(plain_circuit(2, 3)).sample_detectors(20))
        assert same(*want)
        np.random.set_bit_generator(np.random.PCG64(4))
        random.seed(1)
        assert same(next(Program(plain_circuit(2, 3)).iter_detectors(20, chunk_size=20)), want[0])
    finally:
        np.random.set_bit_generator(before)


def test_other_threads_wait_for_the_lock_of_the_circuit():
    """A call that finds no plan reads the store under its lock."""
    circuit = plain_circuit(2, 0)
    store = circuit.__dict__["operations"]
    if not hasattr(store, "lock"):
        return
    done = threading.Event()
    with store.lock:
        thread = threading.Thread(target=lambda: (Program(circuit).sample_detectors(1), done.set()))
        thread.start()
        assert not done.wait(0.1)
    assert done.wait(20)
    thread.join()


FIRST_CALLS = '''
import sys
import numpy as np
from sdim import Circuit, Program
q, kind = int(sys.argv[1]), sys.argv[2]
circuit = Circuit(2, q)
if kind == "sums":
    circuit.add_gate("DETECTOR", expr="0")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="0")
elif kind == "records":
    circuit.add_gates("M", [0, 1])
elif kind == "gate":
    circuit.add_gate("H", 0)
rest = [{}, {"dtype": np.uint8}] + [{"bit_packed": True}] * (q == 2)
rest = rest[int(sys.argv[3]):] + rest[:int(sys.argv[3])]
for shots in (10, 0, 1, 3000):
    for more in rest:
        sums = int(kind == "sums")
        for part in Program(circuit).sample_detectors(shots, **more):
            assert part.shape == (shots, sums) and not part.any()
        records = Program(circuit).sample_measurements(shots, **more)
        width = 2 if kind == "records" else 0
        assert records.shape == (shots, (width + 7) // 8 if "bit_packed" in more else width) and not records.any()
print("ok")
'''


@pytest.mark.parametrize("first", (0, 1, 2))
@pytest.mark.parametrize("kind", ("nothing", "sums", "records", "gate"))
@pytest.mark.parametrize("q", (2, 3))
def test_the_first_call_of_a_process_for_a_circuit_without_noise(q, kind, first, tmp_path):
    """An empty circuit has used nothing of the extension before, and a packed call nothing of NumPy's types."""
    if q > 2 and first == 2:
        return
    path = os.pathsep.join(x for x in sys.path if x)
    done = subprocess.run([sys.executable, "-P", "-c", FIRST_CALLS, str(q), kind, str(first)], capture_output=True, text=True,
                          cwd=tmp_path, env={**os.environ, "PYTHONPATH": path})
    assert done.returncode == 0 and done.stdout == "ok\n", done.stderr[-2000:]


@pytest.mark.parametrize("dtype", (np.uint8, np.uint16, np.uint32, np.uint64))
def test_many_observables_from_a_table(dtype):
    """The observables stand behind the detectors in a row of the table, whose end is the end of the memory."""
    circuit = Circuit(1, 2)
    circuit.add_gate("N1", 0, prob=0.01, noise_channel="f")
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    for _ in range(62):
        circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    for shots in (64, 256, 1000):
        det, obs = Program(circuit).sample_detectors(shots, dtype=dtype)
        assert det.shape == (shots, 1) and obs.shape == (shots, 62) and (obs == det).all()
