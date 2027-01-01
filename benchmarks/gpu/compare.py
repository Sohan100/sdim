"""
Compares the bytes of the event sampler on a GPU with those of the CPU, and times both.

    python benchmarks/gpu/compare.py --out result.txt

perlmutter.sh runs this on a node of Perlmutter. It stops at the first byte that differs, and the exit status is then 1, as
after any other failure. The times of a run with --driver, which puts another library in place of the CUDA driver to test this program, mean nothing.
"""

import argparse
import hashlib
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from report import Report

import sdim
from sdim import Circuit, Program, _backend, _gpu, _gpu_events
from sdim import _frame_forward as forward
from sdim import _measurement_records as measurement_records
from sdim import _poisson_plan as rules
from sdim._codes import generated
from sdim._frame_forward import ForwardShots, plan_of
from sdim._gpu_events import GpuEventStream
from sdim._gpu_frames import GpuFrameStream, frame_plan
from sdim._gpu_records import GpuDenseStream, GpuRecordStream, dense_plan, record_plan
from sdim._poisson_build import build_plan
from sdim._poisson_kernel import EventStream
from sdim._sparse_events import SparseEventStream
from sdim._tasks import _stream_key
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable

BIG = 2147483629        # a large prime below 2^31
SIZES = [10 ** k for k in range(3, 9)]
CASES = [(q, d) for qs in ((2, 3), (5, 257)) for d in (3, 11, 21, 31, 51) for q in qs]
CALL_BYTES = 1 << 32        # the most output of one call, so larger numbers of shots take several calls
# What the CPU gave on another machine, x86-64 with AVX-512.
EXPECTED = {"Random models": "daa4e9d266434629", "Surface codes": "00e9879094fec09c", "Circuits": "110e3a58c94f0352",
            "Records": "db6491969b9d1e0f", "Dense records": "58d3584c9a872e24"}
LONGEST = 2.0               # seconds: a size that should take longer is left out


class Watch:
    """Ends the program if nothing has moved for some time, since a kernel that hangs would keep the node until its limit."""

    def __init__(self, say, seconds):
        self.say, self.seconds, self.at, self.what = say, seconds, time.monotonic(), "the start"
        threading.Thread(target=self._look, daemon=True).start()

    def __call__(self, what):
        self.what, self.at = what, time.monotonic()

    def _look(self):
        # A call of the driver gives the lock of Python back, so this thread runs while the main one waits for a GPU.
        while time.monotonic() - self.at < self.seconds:
            time.sleep(min(1, self.seconds / 4))
        self.say(f"FAILED: no progress for {self.seconds:.0f} s in: {self.what}")
        os._exit(3)


watch = None


class Launches:
    """Counts the launches of each kernel that have work items."""

    def __init__(self):
        self.names, self.count = {}, {}
        for path in sorted((Path(_gpu.__file__).parent / "_gpu_ptx").glob("*.ptx")):
            self.count |= dict.fromkeys(re.findall(r"\.entry (\w+)", path.read_text(encoding="ascii")), 0)
        find, launch = _gpu.Device.kernel, _gpu.launch

        def kernel(device, module, name):
            handle = find(device, module, name)
            self.names[handle] = name
            return handle

        def counted(gpu, handle, arguments, stream):
            self.count[self.names[handle]] += arguments.items > 0
            launch(gpu, handle, arguments, stream)

        _gpu.Device.kernel, _gpu.launch = kernel, counted

    def check(self, say, without=()):
        """`without` are the kernels that this version of sdim has no use for."""
        say("Launches: " + ", ".join(f"{name.removeprefix('sdim_')} {n}" for name, n in self.count.items()))
        if unused := [name for name, n in self.count.items() if not n and name not in without]:
            say.failed = True
            say(f"FAILED: this run never used {', '.join(unused)}, so it says nothing about them.")


# Codes whose records are timed, as (q, d, rounds).
RECORD_CASES = [(2, 3, 3), (3, 3, 3), (2, 21, 21), (3, 21, 21), (2, 5, 1000), (3, 5, 1000), (257, 11, 11)]


def surface_circuit(q, d, p=1e-3, rounds=None):
    return generated("surface_code:rotated_memory_z", distance=d, rounds=rounds or d, dimension=q, after_clifford_depolarization=p,
                        before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)


def surface(q, d, p=1e-3):
    return DetectorErrorModel.from_circuit(surface_circuit(q, d, p))


def random_model(q, width, mechanisms, seed, observables=1):
    """Mechanisms of one to five generators, with probabilities 0 and 1 among them."""
    rng = random.Random(seed)
    out = []
    for _ in range(mechanisms):
        generators = [{t: rng.randrange(1, q) for t in rng.sample(range(width), rng.randint(1, 4))} for _ in range(rng.randint(1, 5))]
        out.append(ErrorMechanism(rng.choice((0.0, 1e-40, 0.001, 0.02, 0.3, 1.0)), generators))
    return DetectorErrorModel(q, width - observables, observables, out)


def tables_model(q):
    """Mechanisms with tables, which need first events, next to lines and spans of rank 1 to 5."""
    a, b = q - 1, max(1, q // 3)
    rates = PauliTable(2, [(1, 0), (0, 1), (1, 1)], [0.02, 0.03, 0.01])
    no_rates = PauliTable(4, [(1, 0, 0, 0), (a, 0, 0, 1), (0, b, 1, 0), (0, 0, 0, 1)], [0.05, 0.1, 0.02, 0.04])
    # Many events in a source, so that a later one has to lose against the first.
    often = PauliTable(2, [(1, 0), (0, 1)], [0.3, 0.6])
    sure = PauliTable(2, [(1, 0), (0, 1)], [0.25, 0.75])
    mechanisms = [ErrorMechanism(p, generators) for p, generators in (
        (0.01, [{0: 1, 3: a}]), (0.05, [{1: 1, 2: b}, {2: 1, 4: a}]), (0.03, [{1: b, 2: 1}, {3: 1}, {5: 1}]),
        (0.02, [{0: 1}, {1: 1}, {2: 1}, {3: 1}, {4: 1, 9: a}]), (1.0, [{10: 1}]))]
    mechanisms += [ErrorMechanism(table.probability, generators, table=table) for table, generators in (
        (rates, [{0: 1, 1: 1}, {1: 1, 2: 1}]), (no_rates, [{3: 1}, {4: 1}, {5: a}, {3: 1, 6: 1}]), (often, [{7: 1}, {8: b}]),
        (often, [{6: 1}, {7: a, 9: 1}]), (sure, [{11: 1}, {10: 1, 11: a}]))]
    return DetectorErrorModel(q, 11, 1, mechanisms)


def random_circuit(q, seed, n=4, length=60):
    """Random gates, measurements, resets and noise of every form, with detectors that are random without noise and constants."""
    noise = [("N1", {"noise_channel": c, "prob": p}) for c in "fpd" for p in (0.02, 0.3, 0.999999, 1.0)]
    noise += [("N2", {"prob": p}) for p in (0.05, 0.3, 0.999999, 1.0)]
    noise += [("N1", {"pauli_probs": {"X": 0.75, "XZ": 0.25}}), ("N1", {"pauli_probs": {"X*": 0.1, "X*Z*": 0.05, "Z*": 0.2}}),
              ("N2", {"pauli_probs": {"X,Z": 0.1, "I,XZ": 0.2}}), ("N2", {"pauli_probs": {"X*,Z*": 0.3, "I,X*Z*": 0.1}})]
    rng, circuit, measured = random.Random(seed), Circuit(n, q), n
    for _ in range(length):
        a, b = rng.sample(range(n), 2)
        kind = rng.random()
        if kind < 0.2:
            circuit.add_gate(rng.choice(("H", "H_INV", "P", "P_INV")), a)
        elif kind < 0.5:
            circuit.add_gate(rng.choice(("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")), a, b)
        elif kind < 0.75:
            gate, params = rng.choice(noise)
            circuit.add_gate(gate, a, *([b] if gate == "N2" else []), **params)
        else:
            gate = rng.choice(("M", "M_X", "RESET"))
            circuit.add_gate(gate, a)
            measured += gate != "RESET"
    circuit.add_gates("M", list(range(n)))
    for k in range(7):
        terms = [f"{rng.randrange(1, min(q, 1000))}*rec[{r}]" for r in rng.sample(range(measured), 3)]
        circuit.add_gate("DETECTOR" if k else "LOGICAL_OBSERVABLE", expr=" + ".join(terms) + f" + {k % q}")
    return circuit


def output(q):
    """The smallest type of the values, and packed bits at q = 2."""
    return np.uint8 if q <= 256 else np.uint16 if q <= 65536 else np.uint32, q == 2


class Difference(Exception):
    pass


def same(what, first, ours, cpu, tile):
    """Raises at the first value that differs. `first` is the number of the shot of row 0 in the stream."""
    if ours.dtype != cpu.dtype or ours.shape != cpu.shape:
        raise Difference(f"{what}: {ours.dtype} {ours.shape} from the GPU, {cpu.dtype} {cpu.shape} from the CPU")
    if not np.array_equal(ours, cpu):
        wrong = np.argwhere(ours != cpu)
        at = tuple(wrong[0])
        where = f"tile {(first + at[0]) // tile}, shot {first + at[0]}, value {at[1]}" if tile else f"index {at}"
        raise Difference(f"{what}: {len(wrong)} of {cpu.size} differ, first at {where}: {ours[at]} from the GPU, {cpu[at]} from the CPU")


def compare_results(what, gpu, cpu, shots, drop):
    """The arrays that the GPU makes of its rows, against NumPy on the rows of the CPU. Both streams move on."""
    def drawn():
        first = cpu._next
        return first, *cpu.sample(shots, np.uint32)

    first, det, obs = drawn()
    for kind, got, rows in zip(("totals of detectors", "totals of observables"), gpu.totals(shots), (det, obs), strict=True):
        same(f"{what}, {kind}", first, got, np.count_nonzero(rows, axis=0), 0)
    first, det, obs = drawn()
    stays = ~det[:, drop].any(axis=1)
    kept = np.packbits(obs[stays] != 0, axis=1, bitorder="little") if gpu.tiles.plan.dimension == 2 else obs[stays]
    same(f"{what}, observables of the shots that stay", first, gpu.observables(shots, drop)[0], kept.astype(gpu.tiles._dtype), 0)
    first, det, obs = drawn()
    shot, column = np.nonzero(det)
    offsets, columns, values = gpu.fired(shots)
    same(f"{what}, offsets of fired detectors", first, offsets, np.searchsorted(shot, np.arange(shots + 1)), 0)
    same(f"{what}, fired detectors", first, columns, column.astype(np.uint32), 0)
    if values is not None:
        same(f"{what}, values of fired detectors", first, values, det[shot, column].astype(values.dtype), 0)
    first = cpu._next
    rows = gpu.on_gpu(shots)
    same(f"{what}, rows that stay on the GPU", first, rows.to_host(), cpu.packed(shots), gpu.tiles.plan.shots)
    rows.close()


def chosen(dem):
    """The first eighth of the detectors, for post-selection."""
    drop = np.zeros(dem.num_detectors, bool)
    drop[:-(-len(drop) // 8)] = True
    return drop


def compare(say, name, models, seeds, quick):
    """Draws calls that start and end inside tiles, and compares every byte. The digest is that of the CPU's bytes."""
    digest, calls, size = hashlib.sha256(), 0, 0
    for model, q, dem in models:
        dtype, packed = output(q)
        plan = build_plan(dem)
        tile = plan.shots
        for seed in seeds:
            gpu, cpu = GpuEventStream(dem, seed, plan=plan), EventStream(dem, seed)
            what, first = f"{model}, q={q}, seed {seed}", 0
            watch(what)
            for shots in (5 * tile + 3, 2 * tile, 40 * tile - 7):
                for kind, a, b in zip(("detectors", "observables"), gpu.sample(shots, dtype, packed),
                                      cpu.sample(shots, dtype, packed), strict=True):
                    digest.update(b.tobytes())
                    size += b.nbytes
                    same(f"{what}, {kind}", first, a, b, tile)
                first += shots
                calls += 1
            if seed == seeds[0]:
                compare_results(what, gpu, cpu, 3 * tile + 5, chosen(dem))
                calls += 4
            gpu.close()
    say(f"{name}: {calls} calls, {size / 1e6:.0f} MB, EQUAL, sha256 {digest.hexdigest()[:16]}")
    expect(say, name, digest, quick)


def expect(say, name, digest, quick):
    if not quick and digest.hexdigest()[:16] != EXPECTED[name]:
        say(f"WARNING: GPU and CPU agree here, but on another machine the CPU gave the sha256 {EXPECTED[name]}")


def xdem_models():
    """Small models with shared gauges, several rotations per shot and an observable."""
    from sdim._magic_xdem import read_xdem
    from sdim.magic import MagicDetectorErrorModel

    # Plain packed rows with and without a separate observable array take
    # different kernels. Check both at the tail of a partial output byte.
    for name, suffix in (("packed", ""), ("readout", " L0")):
        model = read_xdem(f"error(0.001) D0 D8{suffix}\n" * 40)
        yield name, 2, model, {"bit_packed": True}
    yield "bits", 2, read_xdem("""xdem 1 detectors 3 observables 1 gauge 3 hidden 0 tc 0
axis Q0 img D0 L0 gauge g0
axis Q1 img D1 L0 gauge g1
axis Q2 img D0 D1 gauge g0 g1
axis Q3 img D2 L0 gauge g2
error(0.25) D1 x Q0 Q2 rot +Q0 late -Q0
error(0.251) L0 rot -Q1 +Q2
error(0.5) D2 x Q1 Q2 late -Q0 +Q1
error(0.15) D0 D1 rot +Q3
"""), {}
    for q in (2, 3, 257, 65537, 2147483647):
        yield "residues", q, MagicDetectorErrorModel.from_text(f"""DIMENSION {q}
DETECTORS 3
OBSERVABLES 1
AXES 4
GAUGE 2
AXIS A0 T 1 D0=1 D2=-1 | K0=1 K1=1
AXIS A1 T_INV 0 parent=A0 L0=1 | K0=1
AXIS A2 T 0 D1=1 L0=1 | K1=1
AXIS A3 T 0 parent=A2 D1=1 L0=1 |
TABLE T0 2 0.0625:0,1 0.2:1,0 0.05:1,1
ERROR(0.25) D1=-1 A0=1 | L0=1 A2=1
ERROR(0.251) A1=1
ERROR(1.0) A2=1 D0=-1
ERROR(0.15) A3=-1
ERROR[T0] D1=-1 A1=1 | D0=1 A0=-1
"""), {"dtype": "auto"}


def compare_xdem(say, quick):
    """Check calls including a partial last block, before any time is reported for these models."""
    from sdim import _gpu_xdem

    digest, calls = hashlib.sha256(), 0
    for name, q, model, options in xdem_models():
        for seed in ((17,) if quick else (17, 71)):
            sizes = (0, 1, 100000) if quick or seed != 17 else (0, 1, 100000, 1000000)
            for shots in sizes:
                what = f"xDEM {name}, q={q}, seed {seed}, {shots} shots"
                watch(what)
                cpu = model.sample(shots, seed=seed, **options)
                gpu = _gpu_xdem._sample(model, shots, seed=seed, **options)
                for kind, a, b in zip(("detectors", "observables"), gpu, cpu, strict=True):
                    same(f"{what}, {kind}", 0, a, b, 256)
                    digest.update(b.tobytes())
                calls += 1
    say(f"xDEM: {calls} calls, EQUAL, sha256 {digest.hexdigest()[:16]}")


def xdem_times(say, quick):
    """Time whole seeded calls. Both results include preparation and return host arrays."""
    from sdim import _gpu_xdem

    say("\nxDEM, seconds including preparation and return of the arrays to the host")
    say("encoding           q     shots         cpu         gpu")
    for name, q, model, options in xdem_models():
        for shots in ((100000,) if quick else (100000, 1000000)):
            watch(f"times of xDEM {name}, q={q}, {shots} shots")
            cpu = timed(lambda: model.sample(shots, seed=17, **options))
            gpu = timed(lambda: _gpu_xdem._sample(model, shots, seed=17, **options))
            say(f"{name:>8}{q:12}{shots:10}{text(cpu):>12}{text(gpu):>12}")
            if max(cpu, gpu) * 10 > LONGEST:
                break


class CpuFrames:
    """The shots of a circuit from the CPU, with the calls of an `EventStream`."""

    def __init__(self, circuit, seed):
        self.plan, self.seed, self._next = plan_of([circuit], circuit.num_qudits, circuit.dimension), seed, 0

    def sample(self, shots, dtype, packed=False):
        shown = ForwardShots(self.plan, self.seed, self._next + shots)
        outs = [np.empty((shots, (n + 7) // 8 if packed else n), dtype) for n in self.plan.widths]
        shown.fill((self._next, shots), outs, packed)
        self._next += shots
        return outs


def compare_circuits(say, quick):
    """Detector samples from circuits, with calls that cut tiles. One larger call for each surface code is timed."""
    digest, calls, lines = hashlib.sha256(), 0, []
    circuits = [(f"surface code d={d}", d, q, surface_circuit(q, d))
                for q in ((2, 3, BIG) if quick else (2, 3, 5, 257, BIG)) for d in ((3,) if quick else (3, 9, 21))]
    circuits += [(f"random circuit {k}", 0, q, random_circuit(q, k))
                 for q in ((2, 3, BIG) if quick else (2, 3, 4, 6, 257, 65537, BIG)) for k in range(3 if quick else 8)]
    for name, d, q, circuit in circuits:
        n, (dtype, packed) = circuit.num_qudits, output(q)
        watch(f"{name}, q={q}")
        plan = frame_plan([circuit], n, q)
        for seed in range(2):
            gpu, cpu = GpuFrameStream([circuit], n, q, seed, plan=plan), CpuFrames(circuit, seed)
            for shots in (3 * plan.shots + 5, 6 * plan.shots, {3: 1 << 18, 9: 1 << 15, 21: 1 << 12}.get(d, 9 * plan.shots)):
                first = cpu._next
                ours, wanted = [], []
                now = [seconds(lambda: wanted.extend(cpu.sample(shots, dtype, packed))),
                       seconds(lambda: ours.extend(gpu.sample(shots, dtype, packed)))]
                for kind, a, b in zip(("detectors", "observables"), ours, wanted, strict=True):
                    same(f"circuit, {name}, q={q}, seed {seed}, {kind}", first, a, b, plan.shots)
                    digest.update(b.tobytes())
                calls += 1
            gpu.close()
        if d:
            lines.append(f"  q={q} d={d}, {shots} shots: cpu {text(now[0])}, gpu {text(now[1])}")
    say(f"Circuits: {calls} calls, EQUAL, sha256 {digest.hexdigest()[:16]}")
    expect(say, "Circuits", digest, quick)
    say("Seconds for the last call of each surface code, all threads of the CPU against arrays from the GPU:\n" + "\n".join(lines))


class CpuRecords:
    """The records of a circuit from the CPU, with the calls of an `EventStream`."""

    def __init__(self, circuit, seed):
        self.plan = measurement_records.plan_of([circuit], circuit.num_qudits, circuit.dimension)
        self.shots, self._next = measurement_records.RecordShots(self.plan, tuple(map(int, _stream_key(seed))), 1 << 62), 0

    def sample(self, shots, dtype, packed=False, threads=None):
        # The CPU starts at a multiple of 64 shots.
        early = self._next % 64
        out = np.empty((early + shots, self.plan.packed_width if packed else self.plan.columns), dtype)
        self.plan.expect(len(out))
        self.shots.fill((self._next - early, len(out)), out, packed, threads)
        self._next += shots
        return out[early:]


def compare_records(say, quick):
    """Measurement records from relations, with calls that cut tiles, and the results that a GPU makes of them."""
    digest, calls, folded = hashlib.sha256(), 0, 0
    circuits = [(f"surface code d={d}, {rounds} rounds", q, surface_circuit(q, d, rounds=rounds)) for q in ((2, 3, BIG) if quick else (2, 3, 5, 257, BIG))
                for d, rounds in (((3, 12),) if quick else ((3, 3), (9, 9), (5, 100), (21, 21)))]
    circuits += [(f"random circuit {k}", q, random_circuit(q, k))
                 for q in ((2, 3, BIG) if quick else (2, 3, 5, 257, 65537, BIG)) for k in range(3 if quick else 8)]
    # Relations with many terms and constants. The CPU takes frames for some of these at large q, depending on the version.
    small = "small dense circuit"
    circuits += [(small, q, dense_circuit(q, *((24, 4) if q < 257 else (40, 6)), 3)) for q in ((2, 3, BIG) if quick else (2, 3, 5, 257, 65537, BIG))]
    for name, q, circuit in circuits:
        n, (dtype, packed) = circuit.num_qudits, output(q)
        what = f"records, {name}, q={q}"
        watch(what)
        depends = name == small and q >= 257
        if depends and measurement_records.plan_of([circuit], n, q) is None:
            continue
        plan = record_plan([circuit], n, q)
        tile = plan.noise.shots
        folded += len(plan.relations.own) < plan.many_relations
        for seed in range(2):
            gpu, cpu = GpuRecordStream([circuit], n, q, seed, plan=plan), CpuRecords(circuit, seed)
            for shots in (3 * tile + 5, 6 * tile, max(9 * tile, 5000)):
                first, a, b = cpu._next, gpu.sample(shots, dtype, packed), cpu.sample(shots, dtype, packed)
                same(f"{what}, seed {seed}", first, a, b, tile)
                if not depends:
                    digest.update(b.tobytes())
                calls += 1
            if seed == 0:
                rows = cpu.sample(tile + 5, dtype)
                same(f"{what}, totals", 0, gpu.totals(tile + 5)[0], np.count_nonzero(rows, axis=0), 0)
                shot, column = np.nonzero(cpu.sample(tile + 5, dtype))
                same(f"{what}, records that are not zero", 0, gpu.fired(tile + 5)[1], column.astype(np.uint32), 0)
                calls += 2
            gpu.close()
    if not folded:
        raise RuntimeError("no circuit had rounds that a GPU keeps once")
    say(f"Records: {calls} calls, EQUAL, sha256 {digest.hexdigest()[:16]}")
    expect(say, "Records", digest, quick)


def dense_circuit(q, n, layers, rounds):
    """Random pairs of CNOT with noise between measurements of every qudit, so that relations have many records."""
    rng, circuit = random.Random(q), Circuit(n, q)
    circuit.add_gates("H", [k for k in range(n) if rng.random() < 0.5])
    circuit.add_gate("X", 0)
    for _ in range(rounds):
        for _ in range(layers):
            order = rng.sample(range(n), n)
            circuit.add_gates("CNOT", order[::2], order[1::2])
            circuit.add_gates("N2", order[::2], order[1::2], prob=0.002)
        for k in range(n - 1):
            circuit.add_gate("CNOT", k, k + 1)
        circuit.add_gates("M", list(range(n)))
    return circuit


def compare_dense_records(say, quick):
    """Records of circuits whose relations are too long, which come from frames with fills."""
    digest, calls, lines = hashlib.sha256(), 0, []
    for q in (2, 3, BIG) if quick else (2, 3, 5, 257, 65537, BIG):
        n, (dtype, packed) = 300, output(q)
        circuit, what = dense_circuit(q, n, 10, 3), f"records of a dense circuit, q={q}"
        watch(what)
        if measurement_records.plan_of([circuit], n, q, tell=True) is not measurement_records.STOPPED:
            raise RuntimeError(f"{what}: it has short relations")
        plan = dense_plan([circuit], n, q)
        program = Program(circuit)
        shots = 1 << 14 if quick else 1 << 16
        for seed in range(2):
            np.random.seed(seed)
            own = forward._draw_seed()
            gpu, out, ours = GpuDenseStream([circuit], n, q, own, plan=plan), [], []
            np.random.seed(seed)
            now = [seconds(lambda: out.append(program.sample_measurements(shots, bit_packed=packed)))]
            at = 0
            for some in (1, 3 * plan.records.noise.shots + 5):
                same(f"{what}, seed {seed}", at, gpu.sample(some, dtype, packed), out[0][at:at + some].astype(dtype), plan.records.noise.shots)
                at += some
            now.append(seconds(lambda: ours.append(gpu.sample(shots - at, dtype, packed))))
            same(f"{what}, seed {seed}", at, ours[0], out[0][at:].astype(dtype), plan.records.noise.shots)
            digest.update(out[0].astype(dtype).tobytes())
            calls += 3
            gpu.close()
        lines.append(f"  q={q}, {n} qudits, {shots} shots: cpu {text(now[0])}, gpu {text(now[1])}")
    say(f"Dense records: {calls} calls, EQUAL, sha256 {digest.hexdigest()[:16]}")
    expect(say, "Dense records", digest, quick)
    say("Seconds for one call. That of the CPU gives int64 at q > 2:\n" + "\n".join(lines))


def seconds(call):
    start = time.perf_counter()
    call()
    return time.perf_counter() - start


def timed(call):
    """The median of up to five runs after a first one, which gets memory and is not counted unless it is long."""
    watch(watch.what)
    first = seconds(call)
    if first > 1:
        return first
    runs = [seconds(call)]
    while len(runs) < 5 and sum(runs) < 0.6:
        runs.append(seconds(call))
    return statistics.median(runs)


def kept(tiles, shots):
    """Draws whole tiles for `shots` shots and leaves the rows on the GPU."""
    left = -(-shots // tiles.plan.shots)
    with tiles.gpu.current():
        most = tiles._make_pieces(left)
        pieces, at = tiles._pieces[2], 0
        while left:
            piece, now = pieces[at % len(pieces)], min(most, left)
            tiles.gpu.driver.cuStreamSynchronize(piece.stream)
            tiles._draw(piece, at * most, now)
            left, at = left - now, at + 1
        for piece in pieces:
            tiles.gpu.driver.cuStreamSynchronize(piece.stream)


def text(t):
    return "-" if t is None else f"{t:.3g}"


KINDS = "gpu", "gpu rows", "gpu totals", "gpu obs", "gpu fired"


def times(say, q, d, threads):
    watch(f"times of q={q} d={d}")
    dem = surface(q, d)
    plan, (dtype, packed) = build_plan(dem), output(q)
    gpu, cpu = GpuEventStream(dem, 1, plan=plan), EventStream(dem, 1)
    row = sum((n + 7) // 8 if packed else n * np.dtype(dtype).itemsize for n in gpu.columns)

    # As many bytes as a large call has, compared once.
    shots = max(plan.shots, min(1 << 22, (1 << 28) // row))
    for kind, a, b in zip(("detectors", "observables"), gpu.sample(shots, dtype, packed), cpu.sample(shots, dtype, packed), strict=True):
        same(f"surface code d={d}, q={q}, seed 1, {kind}", 0, a, b, plan.shots)
    drop = chosen(dem)
    say(f"\nq={q} d={d}: {row} bytes a shot, tiles of {plan.shots} shots, {len(plan.blocks)} blocks, {shots} shots compared: EQUAL")

    each = max(1, CALL_BYTES // row)

    def calls(sample):
        def run(shots):
            while shots:
                sample(min(shots, each))
                shots -= min(shots, each)
        return run

    ways = [calls(lambda n, t=t: cpu.sample(n, dtype, packed, threads=t)) for t in threads]
    sparse = SparseEventStream(dem, 1)
    ways += [calls(lambda n: sparse.sample_sparse(n, np.uint8 if q <= 256 else np.uint16)), calls(lambda n: gpu.sample(n, dtype, packed)),
             lambda n: kept(gpu.tiles, n), gpu.totals, lambda n: gpu.observables(n, drop), gpu.fired]
    say("shots".rjust(10) + "".join(n.rjust(12) for n in [*(f"cpu {t}" for t in threads), "cpu fired", *KINDS]))
    last = [0.0] * len(ways)
    for shots in SIZES:
        # Ten times the shots take at most ten times the time, up to the scatter of a run.
        now = [None if t is None or 10 * t > LONGEST else timed(lambda w=w: w(shots)) for w, t in zip(ways, last, strict=True)]
        if not any(now):
            break
        last = now
        say(f"{shots:10d}" + "".join(text(t).rjust(12) for t in now))
    gpu.close()


def record_times(say, q, d, rounds, threads):
    """The times of records: arrays from the CPU and from the GPU, and what stays on the GPU."""
    what = f"records of q={q} d={d}, {rounds} rounds"
    watch(f"times of {what}")
    circuit, (dtype, packed) = surface_circuit(q, d, rounds=rounds), output(q)
    made = []
    plan_time = seconds(lambda: made.append(record_plan([circuit], circuit.num_qudits, q)))
    plan, = made
    gpu, cpu = GpuRecordStream([circuit], circuit.num_qudits, q, 1, plan=plan), CpuRecords(circuit, 1)
    row = (plan.records + 7) // 8 if packed else plan.records * np.dtype(dtype).itemsize
    shots = max(plan.noise.shots, min(1 << 20, (1 << 27) // row))
    same(what, 0, gpu.sample(shots, dtype, packed), cpu.sample(shots, dtype, packed), plan.noise.shots)
    noise = sum(part.nbytes for part in plan.noise if isinstance(part, np.ndarray))
    say(f"\n{what}: {row} bytes a shot, {shots} shots compared: EQUAL. {plan.many_relations} relations, {len(plan.relations.own)} of them"
        f"\nkept, {plan.relations.nbytes} bytes, noise {noise} bytes, plan {text(plan_time)} s")
    ways = [lambda n, t=t: cpu.sample(n, dtype, packed, t) for t in threads]
    arrays = len(ways) + 1
    ways += [lambda n: gpu.sample(n, dtype, packed), lambda n: kept(gpu.tiles, n), gpu.totals]
    say("shots".rjust(10) + "".join(name.rjust(12) for name in [*(f"cpu {t}" for t in threads), *KINDS[:3]]))
    last = [0.0] * len(ways)
    for shots in SIZES:
        # No more than one call can hold.
        now = [None if t is None or 10 * t > LONGEST or k < arrays and shots * row > CALL_BYTES else timed(lambda w=way: w(shots))
               for k, (way, t) in enumerate(zip(ways, last, strict=True))]
        if not any(now):
            break
        last = now
        say(f"{shots:10d}" + "".join(text(t).rjust(12) for t in now))
    gpu.close()


def pieces(say):
    """The time of one call with pieces of other sizes than the default."""
    watch("the sizes of pieces")
    dem, usual = surface(2, 21), _gpu_events._PIECE_BYTES
    plan, shots = build_plan(dem), 1 << 20
    out = []
    try:
        for bits in (22, 24, 26, 28, 30):
            _gpu_events._PIECE_BYTES = 1 << bits
            gpu = GpuEventStream(dem, 1, plan=plan)
            out.append(f"{1 << bits - 20} MiB {text(timed(lambda: gpu.sample(shots, np.uint8, True)))}"
                       f" / {text(timed(lambda: kept(gpu.tiles, shots)))}")
            gpu.close()
    finally:
        _gpu_events._PIECE_BYTES = usual
    say(f"Pieces, q=2 d=21, {shots} shots, seconds to arrays / kept on the GPU: " + ", ".join(out))


FIRST = """
import sys, time
start = time.perf_counter()
from sdim import _gpu
from sdim._gpu_events import GpuEventStream
from sdim.dem import DetectorErrorModel, ErrorMechanism
if len(sys.argv) > 1:
    _gpu._LIBRARIES = (sys.argv[1],)
dem = DetectorErrorModel(2, 3, 1, [ErrorMechanism(0.01, [{i: 1}]) for i in range(4)])
import sdim._poisson_kernel
loaded = time.perf_counter()
gpu = _gpu.device()
with gpu.current():
    found = time.perf_counter()
GpuEventStream(dem, 0).totals(1 << 12)
print(f"import {loaded - start:.2f} s, driver and context {found - loaded:.2f} s, kernels and one call {time.perf_counter() - found:.2f} s")
"""


def first_calls(say, driver):
    """What the first call of a new process costs, and what the cache of the driver for compiled kernels saves."""
    with tempfile.TemporaryDirectory() as cache:
        for name, more in (("no cache", {"CUDA_CACHE_DISABLE": "1"}), ("a new cache", {"CUDA_CACHE_PATH": cache}),
                           ("the cache of the run before", {"CUDA_CACHE_PATH": cache})):
            watch(f"the first call of a new process, {name}")
            made = subprocess.run([sys.executable, "-P", "-c", FIRST, *driver], env=os.environ | more, capture_output=True, text=True,
                                  timeout=100)
            if made.returncode:
                raise RuntimeError(made.stderr)
            say(f"First call in a new process, {name}: {made.stdout.strip()}")


def machine(say, threads):
    names = [line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")]
    say(f"sdim {sdim.__version__}, Python {platform.python_version()}, NumPy {np.__version__}")
    say(f"CPU: {names[0] if names else platform.machine()}, {len(os.sched_getaffinity(0))} threads for this program, "
        f"{_backend.native_isa()}, threads timed: {', '.join(map(str, threads))}")
    try:
        fields = "name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max"
        found = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        say("GPUs: " + "; ".join(found.stdout.split("\n")).strip("; "))
    except (OSError, subprocess.TimeoutExpired):
        say("nvidia-smi does not run here")


def check(driver):
    """The exit status is 1 if sdim does not load or the driver refuses a kernel, and 0 without a GPU or with a busy one."""
    if _backend._native() is None:
        print("sdim has no C++ extension here")
        return 1
    if driver:
        _gpu._LIBRARIES = (str(driver.resolve()),)
    try:
        gpu = _gpu.device()
        with gpu.current():
            gpu.free_memory()
            for path in sorted((Path(_gpu.__file__).parent / "_gpu_ptx").glob("*.ptx")):
                for name in re.findall(r"\.entry (\w+)", path.read_text(encoding="ascii")):
                    gpu.kernel(path.stem, name)
    except _gpu.GpuError as error:
        refused = "cuModule" in str(error) and not isinstance(error, _gpu.GpuMemoryError)
        print(f"{'The driver refuses a kernel' if refused else 'No check of the kernels here'}: {error}")
        return int(refused)
    print(f"The driver takes all kernels for {gpu!r}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="a text file that gets a copy of the output")
    parser.add_argument("--minutes", type=float, default=12, help="starts no further timing after this long")
    parser.add_argument("--commit", default="unknown", help="what the first line says")
    parser.add_argument("--quick", action="store_true", help="fewer models, fewer xDEM shots and times of the first four codes only")
    parser.add_argument("--driver", type=Path, help="a library in place of libcuda, to test this program")
    parser.add_argument("--check", action="store_true",
                        help="only sees whether sdim loads here and whether the driver takes the kernels, if there is a GPU")
    parser.add_argument("--hang", type=float, default=120, help="ends the program after so many seconds without progress")
    options = parser.parse_args()
    if options.check:
        return check(options.driver)
    global watch
    start, say = time.monotonic(), Report(options.out)
    watch = Watch(say, options.hang)
    say(f"sdim on a GPU, commit {options.commit}")
    if options.driver:
        say("NOT A GPU: a library stands in for the driver, so the times mean nothing.")
        _gpu._LIBRARIES = (str(options.driver.resolve()),)
    here = len(os.sched_getaffinity(0))
    threads = sorted({1, min(64, here), here})
    machine(say, threads)
    if _backend._native() is None:
        say("FAILED: sdim has no C++ extension here, so the CPU times would be those of the slower kernels.")
        return 1
    if not _gpu.available():
        say(f"FAILED: no GPU. {_gpu.why_not()}")
        return 1
    say(f"sdim uses {_gpu.device()!r}")
    launches = Launches()

    def part(run, *arguments):
        try:
            run(say, *arguments)
        except Difference as error:
            say(f"DIFFERENT: {error}")
            say("Stopped at the first difference.")
            raise SystemExit(1) from None
        except Exception:
            say.failed = True
            say(f"FAILED: {run.__name__}{arguments[:3 if run is record_times else 2] if run in (times, record_times) else ''}\n{traceback.format_exc()}")

    part(first_calls, _gpu._LIBRARIES[:1] if options.driver else ())
    say()

    quick = options.quick
    qs = (2, 3, 257, BIG, BIG - 1) if quick else (2, 3, 4, 5, 6, 7, 9, 16, 251, 255, 256, 257, 1009, 65535, 65536, 65537, BIG, BIG - 1)
    models = [(f"random model of {width} columns", q, random_model(q, width, 80, width)) for q in qs for width in (9, 60, 700)]
    # Observables that start inside a byte and end in another one.
    models += [("random model with 9 observables", q, random_model(q, 22, 80, 22, 9)) for q in qs]
    models += [("model with tables", q, tables_model(q)) for q in qs]
    part(compare, "Random models", models, range(2 if quick else 4), quick)
    ds, ps = ((3,), (1e-3,)) if quick else ((3, 5, 9, 15), (1e-4, 1e-3, 1e-2))
    models = [(f"surface code d={d} p={p}", q, surface(q, d, p)) for q in (2, 3, 5, 257) for d in ds for p in ps]
    part(compare, "Surface codes", models, range(2 if quick else 3), quick)
    part(compare_xdem, quick)
    part(compare_circuits, quick)
    part(compare_records, quick)
    if dense := hasattr(forward, "_zero_records"):
        part(compare_dense_records, quick)
    else:
        say("Dense records: not compared, since the CPU of this version has no frames with fills of records")
    launches.check(say, () if dense else ("sdim_record_frame_fills",))
    if not quick:
        say()
        part(pieces)
    say(f"\nSeconds for all shots, medians. '-' was left out because it would take over {LONGEST:.0f} s."
        "\ncpu N: arrays from N threads. gpu: the same arrays from the GPU, on the host. cpu fired, gpu fired: lists of the"
        "\ndetectors that are not zero, on the host, with all threads for the CPU. gpu rows: packed rows that stay on the GPU."
        "\ngpu totals: how often each column is not zero. gpu obs: the observables of the shots in which the first eighth of"
        "\nthe detectors is zero."
        "\nFor error models the CPU draws the tiles that a call takes in part, so with tiles of 1024 shots the column gpu is a"
        "\ntime of the CPU at 1000 shots."
        f"\nOne call for arrays writes at most {CALL_BYTES >> 30} GiB, and more shots take several calls.")
    skipped, timed_any = [], False
    codes = [(times, (q, d, threads), f"q={q} d={d}") for q, d in CASES]
    codes_records = [(record_times, (*case, threads), "records of q={} d={}, {} rounds".format(*case)) for case in RECORD_CASES]
    # The records come after the codes of q = 2 and 3.
    choices = codes[:4] + codes_records[:2] if quick else codes[:10] + codes_records + codes[10:]
    for run, arguments, name in [(xdem_times, (quick,), "xDEM"), *choices]:
        if time.monotonic() - start > 60 * options.minutes:
            skipped.append(name)
        else:
            timed_any = True
            part(run, *arguments)
    if skipped:
        say("\nNot timed, out of time: " + ", ".join(skipped))
    if not timed_any:
        say("No code was timed.")
    say(f"\n{'FAILED, see above' if say.failed else 'ALL COMPARED BYTES EQUAL'}, after {(time.monotonic() - start) / 60:.1f} minutes")
    return int(say.failed)


if __name__ == "__main__":
    sys.exit(main())
