"""
Checks for wrong results at large sizes. Each check knows its answer without another simulator.

    python benchmarks/large/checks.py [name ...]

A noise gate whose table holds one Pauli with probability 1 shifts its qudit in every shot, so the rows of a circuit of
such gates, classical gates and measurements follow from integer arithmetic. The other checks compare a loop with the same
circuit written out, and one call with the same rows drawn in parts. SDIM_FRAME_EVENTS=1 and SDIM_DEM_EVENTS=1 take the
other samplers. Every check runs in a process of its own.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import time

import numpy as np

BIG = 2147483629
CHECKS = {}


def check(*cases):
    def add(f):
        for case in cases or [()]:
            CHECKS[" ".join([f.__name__, *map(str, case)])] = lambda f=f, case=case: f(*case)
        return f
    return add


def seed(k: int = 5) -> None:
    random.seed(k)
    np.random.seed(k)


def same(a, b, what=""):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise AssertionError(f"{what}: shapes {a.shape} and {b.shape}")
    if not np.array_equal(a, b):
        at = np.argwhere(a != b)
        raise AssertionError(f"{what}: {len(at)} entries differ, the first at {at[0].tolist()}: "
                             f"{a[tuple(at[0])]} and {b[tuple(at[0])]}")


def loops(circuit, times: int, body) -> None:
    store = circuit.__dict__["operations"]
    store._open_loop(times)
    body()
    store._close_loop()


def shift(circuit, qudits, power: int) -> None:
    circuit.add_gate("N1", qudits, pauli_probs={"X" if power == 1 else f"X{power}": 1.0})


def one_qudit_loop(q: int, rounds: int, power: int, quiet: bool = True):
    """
    `rounds` rounds of a quiet flip, a measurement, a reset and a detector, then one sure shift in the last round.
    """
    from sdim import Circuit
    c = Circuit(1, q)

    def body():
        if quiet:
            c.add_gate("N1", 0, noise_channel="f", prob=1e-9)
        c.add_gate("M", 0)
        c.add_gate("RESET", 0)
        c.add_gate("DETECTOR", expr="rec[-1]")
    loops(c, rounds, body)
    shift(c, 0, power)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@check((2, 1 << 20), (2, (1 << 24) + 1000), (3, (1 << 24) + 1000), (BIG, (1 << 24) + 1000))
def last_detector_frames(q, rounds):
    """One detector above 2^24 fires by a known amount in every shot."""
    from sdim import Program
    seed()
    power = 1 if q == 2 else q - 2
    det, obs = Program(one_qudit_loop(q, rounds, power)).sample_detectors(3, dtype="auto")
    same(det[:, -1].astype(np.int64), [power] * 3, "last detector")
    same(obs[:, 0].astype(np.int64), [power] * 3, "observable")
    assert np.count_nonzero(det[:, :-1]) <= 3, np.count_nonzero(det[:, :-1])


@check((2, 1 << 20), (3, 1 << 21), (BIG, 1 << 21))
def last_detector_model(q, rounds):
    from sdim.dem import DetectorErrorModel
    power = 1 if q == 2 else q - 2
    model = DetectorErrorModel.from_circuit(one_qudit_loop(q, rounds, power, quiet=False))
    assert model.num_detectors == rounds + 1
    for sampler in (model.compile_sampler(3, dtype="auto"),):
        det, obs = sampler.sample(3)
        same(det[:, -1].astype(np.int64), [power] * 3, "last detector")
        same(obs[:, 0].astype(np.int64), [power] * 3, "observable")
        assert np.count_nonzero(det[:, :-1]) <= 3


@check(*((q, n) for q in (2, 3, BIG) for n in (1 << 18, (1 << 24) + 1000, 500_000_000)))
def wide_model(q, n):
    """A model with few mechanisms on n detectors: which detectors fire together, how often and by how much."""
    from sdim.dem import DetectorErrorModel, ErrorMechanism
    middle = min(1 << 24, n // 3)
    places = [0, 77, middle - 1, middle, n // 2, n - 2, n - 1]
    pairs = [(places[k], places[-1 - k]) for k in range(3)]
    half = 0.5
    model = DetectorErrorModel(q, n, 1, [ErrorMechanism(half, [{a: 1, b: q - 1, n: 1}]) for a, b in pairs])
    shots = 4000
    rows = model.compile_sampler(3, dtype="auto").sample_sparse(shots)
    rows, observables = rows
    where, value = np.asarray(rows.detector_index).astype(np.int64), np.asarray(rows.value).astype(np.int64)
    shot = np.repeat(np.arange(shots), np.diff(rows.offsets))
    assert set(np.unique(where).tolist()) == {x for pair in pairs for x in pair}, np.unique(where)
    total = np.zeros(shots, object)
    for a, b in pairs:
        same(shot[where == a], shot[where == b], f"shots of {a} and {b}")
        same((value[where == a] + value[where == b]) % q, np.zeros((where == a).sum()), "values")
        rate = (where == a).mean() * len(where) / shots
        want = half * (1 - 1 / q)
        assert abs(rate - want) < 6 * (want / shots) ** 0.5, (rate, want)
        np.add.at(total, shot[where == a], value[where == a])
    same(observables[:, 0].astype(np.int64), (total % q).astype(np.int64), "observable")
    if n < 1 << 25:
        det, _ = model.compile_sampler(3, dtype="auto").sample(20)
        at = np.unique(np.nonzero(det)[1])
        assert set(at.tolist()) <= {x for pair in pairs for x in pair} and len(at) == 6, at


def pattern(q: int, width: int):
    """`width` qudits, every seventh one shifted by its own amount, measured once."""
    from sdim import Circuit
    c = Circuit(width, q)
    want = np.zeros(width, np.int64)
    for k in range(7):
        at = np.arange(k * 1009 % width, width, 7 * 1009)
        power = 1 if q == 2 else (q - 1 - k * (q // 9)) % q or 1
        want[at] = power
        shift(c, at, power)
    c.add_gate("N1", np.arange(width), noise_channel="f", prob=1e-12)
    c.add_gate("M", np.arange(width))
    for k in range(width):
        c.add_gate("DETECTOR", expr=f"rec[{k - width}]")
    return c, want


@check(*((name, *case) for name in ("frames", "records", "model") for case in (
    (2, 1 << 13, (1 << 20) + 77, True), (2, 1 << 16, 70_000, False), (3, 1 << 16, 70_000, False), (BIG, 1 << 14, 80_000, False))))
def many_entries(name, q, width, shots, packed):
    """Outputs with more than 2^32 entries, from the frames and from the model."""
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    circuit, want = pattern(q, width)
    row = np.packbits(want.astype(np.uint8), bitorder="little") if packed else want
    seed()
    if name == "frames":
        out = Program(circuit).sample_detectors(shots, dtype="auto", bit_packed=packed)[0]
    elif name == "records":
        out = Program(circuit).sample_measurements(shots, dtype="auto", bit_packed=packed)
    else:
        out = DetectorErrorModel.from_circuit(circuit).compile_sampler(3, dtype="auto").sample(shots, bit_packed=packed)[0]
    wrong = sum(int(np.count_nonzero(out[a:a + 4096] != row)) for a in range(0, shots, 4096))
    # The quiet gates fire about once in 1e12, so a few entries can differ and no more.
    assert out.shape[0] == shots and wrong <= 3, f"{name}: {wrong} wrong entries"


@check((2, (1 << 31) + 5), (2, (1 << 32) + 5), (3, (1 << 32) + 5))
def many_shots(q, shots):
    """More shots than 32 bits count, for one sure and one rare detector."""
    from sdim import Circuit, Program
    from sdim.dem import DetectorErrorModel
    c = Circuit(2, q)
    shift(c, 0, 1)
    c.add_gate("N1", 1, noise_channel="f", prob=1e-6)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    model = DetectorErrorModel.from_circuit(c)
    for name in ("frames", "model"):
        seed()
        chunk = 1 << 28
        total, places, at = 0, [], 0
        whole = q == 2 and name == "model" or q == 2
        if whole:
            if name == "frames":
                rows = [Program(c).sample_detectors(shots, dtype="auto", bit_packed=True)[0]]
            else:
                rows = [model.compile_sampler(3, dtype="auto").sample(shots, bit_packed=True)[0]]
        elif name == "frames":
            rows = (r[0] for r in Program(c).iter_detectors(shots, chunk_size=chunk, dtype="auto"))
        else:
            sampler = model.compile_sampler(3, dtype="auto")
            rows = (sampler.sample(min(chunk, shots - a))[0] for a in range(0, shots, chunk))
        for part in rows:
            for a in range(0, len(part), 1 << 26):
                block = part[a:a + (1 << 26)]
                sure = block[:, 0] & 1 if whole else block[:, 0]
                rare = block[:, 0] >> 1 if whole else block[:, 1]
                total += int(np.count_nonzero(sure == 1))
                places.append(at + np.flatnonzero(rare))
                at += len(block)
        assert at == shots and total == shots, f"{name}: {at} rows, {total} sure events of {shots}"
        places = np.concatenate(places)
        mean = shots * 1e-6
        assert abs(len(places) - mean) < 6 * mean ** 0.5, f"{name}: {len(places)} rare events, {mean} expected"
        counts = np.bincount(places * 16 // shots, minlength=16)
        assert (abs(counts - mean / 16) < 6 * (mean / 16) ** 0.5).all(), f"{name}: rare events by place {counts}"


def classical(q: int, n: int, layers: int, k: int):
    """A random circuit of classical gates with sure shifts, and (records without noise, their shifts)."""
    from sdim import Circuit
    rng = np.random.default_rng(k)
    c = Circuit(n, q)
    clean, noisy = np.zeros(n, object), np.zeros(n, object)
    out, moved = [], []
    for _ in range(layers):
        at = np.flatnonzero(rng.random(n) < 0.3)
        c.add_gates("X", at)
        clean[at] = (clean[at] + 1) % q
        noisy[at] = (noisy[at] + 1) % q
        order = rng.permutation(n)
        a, b = order[:n // 2], order[n // 2:2 * (n // 2)]
        name = "CNOT" if rng.random() < 0.5 else "CNOT_INV"
        c.add_gates(name, a, b)
        sign = 1 if name == "CNOT" else -1
        clean[b] = (clean[b] + sign * clean[a]) % q
        noisy[b] = (noisy[b] + sign * noisy[a]) % q
        if q > 2:
            factor = int(rng.integers(2, q))
            at = np.flatnonzero(rng.random(n) < 0.3)
            c.add_gate("MUL", at.tolist(), a=factor)
            clean[at] = clean[at] * factor % q
            noisy[at] = noisy[at] * factor % q
        at = np.flatnonzero(rng.random(n) < 0.05)
        power = int(rng.integers(1, q))
        shift(c, at.tolist(), power)
        noisy[at] = (noisy[at] + power) % q
        at = np.flatnonzero(rng.random(n) < 0.2)
        c.add_gates("M", at)
        out.extend(clean[at])
        moved.extend(noisy[at])
    c.add_gates("M", np.arange(n))
    out.extend(clean)
    moved.extend(noisy)
    return c, np.array(out, np.int64), np.array(moved, np.int64)


@check((2, 1000), (2, 12_000), (3, 1000), (3, 1100), (65537, 1100), (BIG, 1000), (BIG, 1100))
def classical_records(q, n):
    """Records of the tableau shot, with and without noise, and of the frames, against integer arithmetic."""
    from sdim import Program
    c, clean, noisy = classical(q, n, 12, 3)
    seed()
    same(Program(c.without_noise()).sample_measurements(1, method="tableau")[0], clean, "clean shot")
    same(Program(c.copy()).sample_measurements(1, method="tableau")[0], noisy, "noisy shot")
    for shots in (1, 70, 1025):
        rows = Program(c.copy()).sample_measurements(shots, dtype="auto")
        same(rows.astype(np.int64), np.broadcast_to(noisy, rows.shape), f"{shots} frames")


@check((3, 300), (65537, 300), (BIG, 300), (BIG, 1500))
def weighted_detectors(q, n):
    """Detectors that add records with random coefficients below q, from the frames and from the model."""
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    c, clean, noisy = classical(q, n, 6, 4)
    rng = np.random.default_rng(6)
    m = len(clean)
    moved = [(int(b) - int(a)) % q for a, b in zip(clean, noisy)]
    want = []
    for _ in range(60):
        picks = rng.choice(m, 40, replace=False)
        coefs = rng.integers(max(1, q - q // 3), q, 40)
        c.add_gate("DETECTOR", expr="+".join(f"{x}*rec[{k - m}]" for k, x in zip(picks.tolist(), coefs.tolist())))
        want.append(sum(int(x) * moved[k] for k, x in zip(picks, coefs)) % q)
    seed()
    for name, det in (("frames", Program(c).sample_detectors(1100, dtype="auto")[0]),
                      ("few frames", Program(c).sample_detectors(3, dtype="auto")[0]),
                      ("model", DetectorErrorModel.from_circuit(c).compile_sampler(3, dtype="auto").sample(1100)[0])):
        same(det.astype(np.int64), np.broadcast_to(want, det.shape), name)


def memory(q, d, rounds, flat=False, family="surface_code:rotated_memory_z", p=0.003):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("sdim._codes", Path(__file__).resolve().parent / "_codes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    c = module.generated(family, distance=d, rounds=rounds, dimension=q, after_clifford_depolarization=p,
                         before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)
    if flat:
        c.operations        # the list of instructions of every round
    return c


@check((2, 11, 300), (2, 41, 41), (3, 11, 300), (3, 27, 27), (BIG, 11, 300), (BIG, 27, 27))
def loop_and_flat(q, d, rounds):
    """The same rows from a circuit with its loop and from its list of instructions."""
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    for shots in (1, 300):
        for name in ("sample_detectors", "sample_measurements"):
            got = []
            for flat in (False, True):
                seed()
                out = getattr(Program(memory(q, d, rounds, flat)), name)(shots, dtype="auto")
                got.append(np.hstack(out) if type(out) is tuple else out)
            same(*got, f"{name} {shots}")
    rows = [DetectorErrorModel.from_circuit(memory(q, d, rounds, flat)).compile_sampler(3, dtype="auto").sample(300)
            for flat in (False, True)]
    same(rows[0][0], rows[1][0], "model")
    same(rows[0][1], rows[1][1], "model observables")


@check((2, 31), (3, 21), (BIG, 21), (2, 71))
def whole_and_parts(q, d):
    """One call against the same shots drawn in parts."""
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    circuit = memory(q, d, d)
    shots = 3000 if d < 50 else 1100
    for name in ("detectors", "measurements"):
        seed()
        whole = getattr(Program(circuit), "sample_" + name)(shots, dtype="auto")
        seed()
        parts = list(getattr(Program(circuit), "iter_" + name)(shots, chunk_size=577, dtype="auto"))
        if name == "detectors":
            whole, parts = whole[0], [p[0] for p in parts]
        same(whole, np.concatenate(parts), name)
        del whole, parts
    model = DetectorErrorModel.from_circuit(circuit)
    whole = model.compile_sampler(3, dtype="auto").sample(shots)[0]
    sampler = model.compile_sampler(3, dtype="auto")
    same(whole, np.concatenate([sampler.sample(n)[0] for n in (shots // 3, shots - shots // 3)]), "model")


@check((2, 5, 200_000), (3, 5, 100_000), (2, 3, 1_000_000))
def rates_along_the_loop(q, d, rounds):
    """The rate of events in each twentieth of a long memory, and against a short one."""
    from sdim import Program
    seed()
    det = Program(memory(q, d, rounds)).sample_detectors(40, dtype="auto")[0]
    short = Program(memory(q, d, 60)).sample_detectors(200_000, dtype="auto")[0]
    w = d * d - 1
    mean = np.count_nonzero(short[:, 20 * w:40 * w]) / short[:, 20 * w:40 * w].size
    size = det.shape[1] // 20
    for k in range(20):
        part = det[:, k * size:(k + 1) * size]
        rate = np.count_nonzero(part) / part.size
        # Events come in pairs, which doubles the variance at most four times.
        assert abs(rate - mean) < 6 * (4 * mean / part.size + 4 * mean / short[:, 20 * w:40 * w].size) ** 0.5, (k, rate, mean)


@check((2, 41), (3, 31), (BIG, 21))
def decoded_in_parts(q, d):
    """Predictions of a batch against the same shots alone and on four threads, and through the text of the model."""
    import tempfile
    from pathlib import Path
    from sdim.dem import DetectorErrorModel
    sys.path.insert(0, os.environ.get("SHEPHERD") or str(Path(__file__).resolve().parents[2] / "shepherd" / "src"))
    from shepherd.decoder import Decoder
    model = DetectorErrorModel.from_circuit(memory(q, d, d, p=0.001))
    with tempfile.TemporaryDirectory() as to:
        model.write_to_file(to + "/m")
        again = DetectorErrorModel.read_from_file(to + "/m")
    det = model.compile_sampler(3, dtype="auto").sample(200)[0]
    same(det, again.compile_sampler(3, dtype="auto").sample(200)[0], "model read from its text")
    for name in ("union_find", "pymatching"):
        decoder = Decoder.create(name).compile_decoder_for_dem(model)
        batch = decoder.decode_shots(det)
        same(batch, np.concatenate([decoder.decode_shots(det[k:k + 1]) for k in range(len(det))]), name)
        same(batch, decoder._decode_shots_threads(det, 4), name + " on four threads")


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        if os.environ.get("SDIM_FRAME_EVENTS") == "1" or os.environ.get("SDIM_DEM_EVENTS") == "1":
            try:                            # later commits have one switch and don't read the variables
                from sdim import _streams
                _streams.EVENTS = True
            except ImportError:
                pass
        CHECKS[sys.argv[2]]()
        return 0
    wanted = [n for n in CHECKS if not sys.argv[1:] or any(n.startswith(a) for a in sys.argv[1:])]
    bad = 0
    for name in wanted:
        began = time.perf_counter()
        try:
            done = subprocess.run([sys.executable, __file__, "--one", name], capture_output=True, text=True, timeout=300)
            said = "ok" if done.returncode == 0 else (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
        except subprocess.TimeoutExpired:
            said = "time limit"
        bad += said != "ok"
        print(f"{name:45s} {time.perf_counter() - began:6.1f} s  {said[:300]}", flush=True)
    return bad > 0


if __name__ == "__main__":
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000" if "--one" in sys.argv else "0")
    os.environ.setdefault("NUMBA_NUM_THREADS", "4")
    sys.exit(main())
